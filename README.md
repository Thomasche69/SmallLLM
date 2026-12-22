# SmallLLM — From-Scratch Absorbed MLA, Sparse Top-2 MoE & Hybrid Muon Language Model

**Repository:** [github.com/Thomasche69/SmallLLM](https://github.com/Thomasche69/SmallLLM/tree/main)  
**Companion Writeup:** [sites.google.com/fis.edu/aiwebsite/ai-projects/small-llm-project](https://sites.google.com/fis.edu/aiwebsite/ai-projects/small-llm-project)  
**Status:** Frozen v1 Research Prototype — systems & pretraining findings directly guided the larger-scale successor **[`fishGPT`](https://github.com/Thomasche69/fishgpt)**  
**Stack:** Pure PyTorch (`torch.compile`, AMP) · Custom Absorbed MLA · Sparse SwiGLU MoE · Hybrid Muon + AdamW · HuggingFace `datasets`

---

## 1. TL;DR & Verified Engineering Summary

**SmallLLM** (`MinimalLLM`) is a `110.25M`-parameter (`46.49M` active/token) decoder-only language model I built from scratch in pure PyTorch to test whether frontier architectural primitives—DeepSeek-V2/V3-style **absorbed Multi-Head Latent Attention (MLA)** with YaRN-ready decoupled RoPE, **Sparse Top-2 SwiGLU Mixture of Experts (MoE)**, and a compiled **Hybrid Muon + AdamW** optimizer—compose cleanly at single-GPU (`1 × Colab A100`) scale.

Beyond implementing the architecture and pretraining it on `HuggingFaceTB/smollm-corpus` (`cosmopedia-v2`, reaching **`2.5998` val loss / `13.46` perplexity / `47.07%` next-token accuracy** with balanced `~0.06` MoE aux loss), I built a reproducible local verification and systems profiling suite on the exact repository modules (`model.py`, `MuonOptim.py`, `Config.py`) to stress-test numerical correctness, FLOPs/memory bottlenecks, and pretraining failure modes. I intentionally kept **SmallLLM** frozen as my v1 single-GPU baseline and carried every architectural, kernel, and optimization finding directly into **[`fishGPT`](https://github.com/Thomasche69/fishgpt)**—my larger-scale Qwen3.5-derived hybrid successor (`fish_s` 87.5M trained on `4.43B` tokens + `fish_l` 465.4M dense in development):

| Axis | Verified Measurement | Core Research / Systems Insight |
| :--- | :--- | :--- |
| **Scale & Sparsity** | **110.25M** unique params (**46.49M active/tok = `42.2%`**) · `108.6M` Fwd / `325.8M` Train FLOPs/tok (`T=1024`) | Pairing a `49,152` vocab with `d_model=384` makes the weight-tied **LM head consume `34.8%` of total forward FLOPs** (`37.75M` / `108.6M`). |
| **MLA Correctness & KV Cache** | Absorbed vs. materialized max err: **`5.36e-7`** (FP32) / `4.88e-4` (FP16). Cache equiv: **`3.34e-6`**. Footprint: **`96` floats/tok/layer** (`8.0×` smaller than Std MHA · `2.0×` vs GQA-2 · **MQA-parity**). Measured decode speedup: **`3.78×`** @ `T=768` | Weight absorption is mathematically exact and keeps per-token decode flat (`~25 ms/tok` on MPS), achieving MQA-sized cache while preserving 8-head up-projection expressivity. |
| **Systems Bottleneck** | Layer microbenchmark (`B=4, T=256`, MPS): `1× MLA = 1.01 ms`, `1× Iso-FLOP Dense = 1.51 ms`, **`1× Python-Loop MoE = 12.20 ms` (`8.10×` slower!)** | Iterating `for expert_idx in range(8): if expert_mask.any():` introduces **48 host-device syncs/forward**, accounting for `92.4%` of block wall-clock time. |
| **Muon & Controlled Ablation** | Real `MinimalLLM` grad conditioning under 5× NS5: **κ reduced `238×–410×`**. Controlled 2L ablation (byte Shakespeare, 160 opt steps): **Muon + Fixed Cosine `1.982`** vs Muon + Buggy Uncooled `2.007` vs **AdamW `2.408`** (`-0.426` nats) | Directly quantifies both Muon's convergence advantage and the exact penalty (`+0.025` nats) of the committed `4×` `grad_accum` LR-horizon bug that halted A100 training at **90.5% peak LR (`0.0634`)**. |
| **Scaling & Data Diagnosis** | `200M–368.6M` train tokens (`65.2–120.1 PFLOPs`) = **`0.22–0.40×` Chinchilla active optimal** (`930M`) & only **`50–92M` tokens/expert** | Quantitatively explains qualitative repetition at inference—compounded by missing `<eos>` document delimiters in `utils.py` and `12,288` dead `wkv_b.bias` params. |

---

## 2. Architecture: Absorbed MLA + Sparse Top-2 MoE (`model.py`)

`MinimalLLM` uses a 6-layer Pre-Norm `RMSNorm(eps=1e-6)` decoder backbone (`d_model=384`, `n_heads=8`, `d_ff=1536`, `Dropout(0.1)`), scales token embeddings by $\sqrt{384}$, ties `lm_head.weight` to `token_embedding.weight` (`49,152 × 384`), and supports a single-flag `cache: bool` toggle so training runs without allocating cache buffers while inference writes incrementally to compressed latent buffers.

![SmallLLM Absorbed MLA and Sparse Top-2 MoE Architecture](docs/images/smallllm_architecture.png)

### 2.1 Multi-Head Latent Attention (MLA) with Matrix Weight Absorption

Rather than caching full per-head Keys and Values, `MultiHeadAttention` projects each token $x \in \mathbb{R}^{384}$ through `wkv_a` into a shared 64-dim latent vector $c_{\text{KV}} = \text{RMSNorm}(W_{\text{KV}}^A x_{:64})$ and a shared 32-dim YaRN-rotated positional key $k_{\text{pe}} = \text{RoPE}(W_{\text{KV}}^A x_{64:})$. On the query side (`q_lora_rank=0`), `wq` projects directly into `8` heads of `160` dims split into content $q_{\text{nope}} \in \mathbb{R}^{H \times 128}$ and rotary $q_{\text{pe}} \in \mathbb{R}^{H \times 32}$.

To avoid decompressing cached $c_{\text{KV}}$ vectors at decode time, the key up-projection slice $W_{UK} = W_{\text{KV}}^B[:, :128] \in \mathbb{R}^{H \times 128 \times 64}$ is **absorbed into $q_{\text{nope}}$** via `torch.einsum("bshd,hdc->bshc", q_nope, wkv_b[:, :128])`:

$$\text{scores} = \frac{1}{\sqrt{160}}\Bigl(\bigl(q_{\text{nope}} W_{UK}\bigr) c_{\text{KV}}^\top + q_{\text{pe}} k_{\text{pe}}^\top\Bigr), \qquad \text{out} = W_O\Bigl(\bigl(\text{softmax}(\text{scores})\, c_{\text{KV}}\bigr) W_{UV}^\top\Bigr)$$

- **Verified Numerical Equivalence:** Comparing my absorbed `einsum` path against an explicit decompressed (materialized) reference `K = c_KV @ W_UK^T, V = c_KV @ W_UV^T` confirms exact algebraic equivalence (`max |y_abs - y_mat| = 5.36e-7` in FP32, `4.88e-4` in FP16, `3.91e-3` in BF16).
- **Head-Dimension Scaling Tradeoff (`d_model=384` vs. DeepSeek `d_model=5120`):** Porting DeepSeek's large head widths (`qk_nope=128, v=128`) directly onto `d_model=384` expands `n_heads × qk_head_dim = 1,280` (`3.33× d_model`) and `n_heads × v_head_dim = 1,024` (`2.67× d_model`), increasing attention weight count to `6.34M` (`1.79×` standard MHA). While this provides high representational headroom per head, scaling `qk_nope` and `v_head_dim` down to `48–64` is a cleaner FLOPs/parameter balance at `d_model=384`.
- **YaRN Context-Extension Readiness:** `precompute_freqs_cis` implements YaRN ramp interpolation (`beta_fast=32`, `beta_slow=1`, `rope_factor=40`, `original_seq_len=4096`) and `mscale` temperature scaling, remaining dormant at `max_seq_len=1024` and engaging automatically if extended beyond `4096`.

### 2.2 Sparse Top-2 SwiGLU Mixture of Experts

Each layer replaces its dense FFN with `8` `SwiGLU` experts (`W_2(SiLU(W_1 x) ⊙ W_3 x)`, `384 → 1536 → 384`, `1.77M` params/expert). `TopKRouter` adds Gaussian noise $\epsilon \sim \mathcal{N}(0, 0.1^2)$ during training, dispatches each token to its Top-2 experts (`25%` FFN compute), and applies Switch-Transformer auxiliary load balancing:

$$\mathcal{L}_{\text{aux}}^{(\ell)} = \alpha \cdot N \sum_{i=1}^{N} f_i \, P_i \qquad (\alpha = 0.01,\; N = 8)$$

Under perfectly uniform routing ($f_i = P_i = 1/8$), $\mathcal{L}_{\text{aux}}^{(\ell)} = 0.01$, giving a 6-layer theoretical optimum of **`0.0600`**—matching both my live forward verification (`0.0612`) and the A100 training telemetry (`~0.06` throughout), confirming zero expert collapse.

---

## 3. Parameter, FLOPs, Chinchilla & Fair KV-Cache Accounting

![SmallLLM Parameters, FLOPs Budget and Fair KV-Cache Comparison](docs/images/smallllm_params_and_kvcache.png)

### 3.1 Parameters & Forward Compute Budget (`T = 1,024`, `vocab_size = 49,152`)

| Component | Exact Unique Params (% Total) | Active / Token | Fwd FLOPs / Token (% Total) | Optimizer Assignment |
| :--- | :---: | :---: | :---: | :--- |
| **MoE Experts (`6 × 8` SwiGLU)** | **85,008,384 (77.11%)** | 21,252,096 *(2/8)* | **42.50M (39.1%)** | **Muon** (weights) · **AdamW** (`linear3.bias`) |
| **Token Embedding** *(tied w/ LM Head)* | 18,874,368 (17.12%) | 18,874,368 | **37.75M (34.8%)** *(LM Head)* | **AdamW** |
| **MLA Attention (`6` layers)** | 6,339,264 *(incl. `12,288` dead bias)* (5.75%) | 6,339,264 | 28.36M (26.1%) *(12.6M proj + 15.7M dense attn†)* | **Muon** (weights) · **AdamW** (biases/norm) |
| **MoE Routers + RMSNorms** | 23,424 (0.02%) | 23,424 | <0.04M (<0.1%) | **Muon** (routers) · **AdamW** (norms) |
| **Total** | **110,245,440 (`110.25M`)** | **46,489,152 (`42.2%`)** | **108.61M Fwd · 325.84M Train** | **Muon: `91.27M` (82.8%) · AdamW: `18.98M` (17.2%)** |

*†`15.73M` attention FLOPs reflect the code's dense unmasked `einsum` over full `T=1,024` (i.e., `2×` FlashAttention's causal lower-triangle compute).*

### 3.2 Fair KV-Cache Comparison (Grounded Against Standard MHA, GQA & MQA)

Because `SmallLLM` uses expanded head widths (`qk=160, v=128`), comparing MLA (`96` floats/tok/layer) solely against an uncompressed expanded MHA (`2,304` floats → `24.0×`) overstates real-world savings. The fair iso-`d_model=384` comparison shows MLA's true systems niche:
- **vs. Standard MHA (`d_model=384`, `8×48` K & V = `768` floats):** **`8.0×` smaller (`87.5%` memory saved)** — `108 MB` vs `864 MB` at `T=4,096, B=24, 6L, FP16`.
- **vs. GQA-2 (`2` KV heads = `192` floats):** **`2.0×` smaller (`50%` saved)**.
- **vs. MQA (`1` KV head = `96` floats):** **`1.0×` exact memory parity**, while replacing MQA's single shared K/V head with learned low-rank multi-head up-projections (`W_UK`, `W_UV`) that avoid MQA's quality degradation.

### 3.3 Chinchilla Scaling & Pretraining Compute Diagnosis

At `325.84M` training FLOPs/token (`3 × 108.61M`), the configured `15,000` micro-steps (`B=24 × T=1024 × 15,000 = 368.64M` tokens) represent **`120.1 PFLOPs`** (and the reported `~200M`-token A100 pretraining run represents **`65.2 PFLOPs`**). Against the Chinchilla compute-optimal heuristic ($D \approx 20 N$):
- **Active-parameter optimal (`46.49M`):** `930M` tokens → the `200M` run is **`0.22×` Chinchilla optimal** (`4.6×` undertrained).
- **Total-parameter optimal (`110.25M`):** `2,205M` tokens → **`0.09×` optimal** (`11×` undertrained).
- **Per-Expert Starvation:** Because Top-2/8 routing routes only `25%` of tokens to each expert, every individual expert saw just **`~50M` tokens** (`~92M` at full config)—directly explaining why qualitative generations showed coherent syntax and basic `numpy`/`scikit-learn` recall yet lapsed into repetition under uncertainty.

---

## 4. Hybrid Muon Mechanics, Real Gradient Spectra & LR Schedule Post-Mortem

Standard momentum in AdamW often concentrates updates in a handful of high-energy singular directions. **Muon** (`MuonOptim.py`) orthogonalizes Nesterov momentum (`momentum=0.95`) for hidden 2D weight matrices (`82.8%` of params) via 5 `bfloat16` quintic Newton-Schulz iterations (`@torch.compile`):

$$X_0 = \frac{G}{\|G\|_F + 10^{-7}}, \qquad X_{k+1} = a X_k + \bigl(b X_k X_k^\top + c (X_k X_k^\top)^2\bigr) X_k, \qquad (a,b,c)=(3.4445, -4.7750, 2.0315)$$

scaled by aspect ratio $\sqrt{\max(1, H/W)}$, while AdamW (`lr = 0.1 × muon_lr = 0.007`, `wd=0.1`) stabilizes embeddings, norms, and 1D biases.

![Real MinimalLLM Gradient Conditioning Under Muon NS5 and LR Schedule Post-Mortem](docs/images/smallllm_muon_and_schedule.png)

### Key Optimization Findings
1. **Real `MinimalLLM` Gradient Conditioning (Panel A):** Running `zeropower_via_newtonschulz5` on actual backward-pass gradients from `MinimalLLM` collapses matrix condition numbers by **`238×–410×`**: `Expert W1 [1536×384]` drops `κ: 7,497 → 31.6`, `MLA W_o [384×1024]` drops `17,807 → 43.4`, `MLA W_kv_b [2048×64]` drops `2,004 → 5.8`, and `MoE Router [8×384]` drops `570 → 1.9`. The sharp spectral cliff visible on `Expert W1` and `MLA W_o` follows directly from the quintic map $p(\sigma)$ inset: singular values above the unstable threshold are rapidly lifted into `[0.7, 1.3]`, while near-zero noise directions stay damped.
2. **Schedule Horizon Bug Post-Mortem (Panel B):** In `train_moe.py`, `scheduler.step()` runs once per optimizer step (`every grad_accum=4 micro-steps` → `3,750` total steps), yet `lr_lambda` compares against `max_steps = 15,000` (`warmup = 750`). Consequently, training spent `20%` of its budget warming up (plus a wasted `lr=0` at `step=0`) and **terminated at `progress = 3000/14250 = 0.211` — i.e., `90.5%` of peak LR (`0.0634`), completely missing the cosine cooldown phase!**
3. **Additional Muon Nuances Identified:** (a) `Muon` currently applies **zero weight decay** (`82.8%` of params are unregularized over long runs—decoupled weight decay `wd=0.01–0.1` should be added); (b) `setup_muon_optimizer` routes the `8 × 384` **MoE router gate** to Muon (`lr=0.07`) rather than AdamW, risking overly aggressive router logit swings; and (c) `@torch.compile` on `zeropower_via_newtonschulz5` is invoked across 7 distinct matrix shapes (close to Dynamo's default recompilation cache limit of `8`).

---

## 5. Systems Profiling & Controlled Diagnostic Ablation

Because the original Colab A100 checkpoint (`final_model.pt`) is not stored in Git, I ran three local empirical experiments directly against `model.py` and `MuonOptim.py` on Apple MPS to establish hard systems numbers and verify the optimization/schedule hypotheses:

![Measured Systems Profiling and Controlled Diagnostic Ablation](docs/images/smallllm_systems_and_ablation.png)

### 5.1 KV-Cache Speedup & Numerical Proofs (Panel A)
- **Exact Logit Equivalence:** Over a 10-token prefill + 6 single-token incremental decode steps, `cache=True` matches full uncached recomputation (`cache=False`) to **`3.34e-6` max absolute logit error** in FP32.
- **Measured Decode Scaling (`B=1`, MPS):** Cached decoding stays flat at `24.6–30.1 ms/tok` across `T ∈ [64, 768]`, delivering a **`2.02×` (`T=64`) → `3.78×` (`T=768`: `25.59 ms` vs. `96.85 ms/tok`)** wall-clock speedup.

### 5.2 Exposing the `8.1×` Python MoE Dispatch Bottleneck (Panel B)
Benchmarking individual layer modules at `B=4, T=256` on MPS reveals a massive systems gap between theoretical FLOPs and wall-clock execution:
- `1× MLA Attention`: **`1.01 ms`**
- `1× Iso-FLOP Dense SwiGLU FFN` (`d_ff = 2 × 1536 = 3072`, identical active FLOPs to Top-2 MoE): **`1.51 ms`**
- **`1× MixtureOfExperts` (current Python loop over 8 experts): `12.20 ms` — `8.10×` slower than iso-FLOP dense (`92.4%` of block latency)!**
- **Root Cause:** `for expert_idx in range(8): if expert_mask.any():` triggers **48 device-to-host synchronizations per forward pass** (6 layers × 8 experts), launches sequential small GEMMs, and creates dynamic token counts that defeat `torch.compile`. Replacing this loop with token-permutation scatter-gather + grouped GEMM (`torch._grouped_mm` / MegaBlocks) is the single highest-ROI systems speedup.

### 5.3 Controlled Diagnostic Ablation: Muon vs. AdamW & Cosine Cooldown (Panel C)
To empirically isolate Muon and the cosine-cooldown bug using the exact `MinimalLLM` MLA+MoE architecture, I ran a matched-seed (`seed=42`) diagnostic ablation on a compact 2-layer, 4-expert (`top_k=2`), `d_model=192` slice trained on byte-level Tiny Shakespeare (`vocab=256`, `batch_size=16`, `seq_len=128`, `160` optimizer steps = `327.7K` tokens; `muon_lr=0.04` with `wd=0` + AdamW aux `lr=4e-3`, vs. pure `AdamW` at `lr=3e-3, β=(0.9, 0.95), wd=0.1`):

| Controlled Variant (Exact Repo Modules) | End LR | Final Aux Loss *(Opt = 0.02)* | Final Val Loss (nats) | Δ vs. AdamW |
| :--- | :---: | :---: | :---: | :---: |
| **AdamW Baseline** (`lr=3e-3`, `β=(0.9, 0.95)`, fixed cosine) | `0.00030` | `0.0202` | `2.4080` | — |
| **Hybrid Muon + Buggy Uncooled Schedule** *(replicates `4×` horizon bug)* | `0.03620` | `0.0220` | `2.0070` | `-0.4010` nats |
| **Hybrid Muon + Corrected Cosine Schedule** *(decays to 10% floor)* | `0.00400` | **`0.0200`** | **`1.9820`** | **`-0.4260` nats** |

Over this 160-step controlled horizon, Hybrid Muon reaches **`-0.426` nats** lower validation loss than the fixed-LR AdamW run, and fixing the `4×` LR horizon bug recovers an additional **`-0.025` nats** (clearly visible in the steps `80–160` cooldown zoom inset) while maintaining exact uniform expert routing (`aux = 0.0200`). *Methodological caveat:* This is a single-seed, fixed-LR diagnostic ablation intended to verify optimizer mechanics and cooldown behavior on the repo's exact code—AdamW's early plateau after step 40 was not LR-swept across `[1e-3, 1e-2]`, and Muon ran with `wd=0` vs. AdamW `wd=0.1`, so the `-0.426` nat margin reflects this fixed-hyperparameter comparison rather than a fully tuned scaling-law sweep.

---

## 6. Pretraining Pipeline & v1 Engineering Post-Mortem

```mermaid
flowchart LR
    HF["HuggingFace Stream<br/>cosmopedia-v2 (text col)"] --> TOK["SmolLM-135M BPE<br/>vocab=49,152"]
    TOK --> CACHE[("Pickle Cache<br/>tokenized_data_*.pkl")]
    CACHE --> DS["TextTokenDataset<br/>90/10 split · stride=1024<br/>(non-overlapping)"]
    DS --> TR["train_moe.py<br/>B=24 × accum=4 = 98,304 tok/step<br/>Hybrid Muon + AdamW + AMP"]
    TR --> CKPT[("final_model.pt")]
```

### Post-Mortem: Silent ML & Systems Issues Surfaced in SmallLLM (v1)

Splitting the original Colab notebook into standalone `.py` modules left minor script-wiring bugs alongside deeper pretraining and systems bottlenecks uncovered by my post-hoc audit. Rather than rewriting this archival v1 repository in place, I preserved `SmallLLM` as a transparent baseline and resolved every finding systematically in **[`fishGPT`](https://github.com/Thomasche69/fishgpt)**:

| Severity | File & Location | Root Cause Found in SmallLLM (v1) | Resolution Shipped in [`fishGPT`](https://github.com/Thomasche69/fishgpt) |
| :---: | :--- | :--- | :--- |
| **Research / Silent** | `utils.py` (L91–92) | `tokenizer.encode(text, add_special_tokens=False)` concatenates 300k docs with **no `<eos>` separator** — model trains across unrelated docs and never learns `eos_token_id` stopping. | Appends `<\|endoftext\|>` separators (`encode_special_tokens=True`) and threads `doc_ids`/`cu_seqlens` across RoPE, causal `Conv1d`, SDPA, and DeltaNet (**`0.00e+00` verified cross-doc leak**). |
| **Research / Silent** | `train_moe.py` (L44, L98–116) | `scheduler.step()` runs `3,750` times against a `15,000`-step horizon (`warmup=750`, `step=0 → lr=0`), halting training at **`90.5%` peak LR** with zero cooldown. | Drives explicit **WSD (`wsd` / `constant` → `decay`)** strictly by optimizer steps (`batch_tokens = 524,288`) with full linear cooldown to zero. |
| **Systems / Dead Code** | `model.py` (L131, L173) & `Config.py` | `attention_bias=False` is ignored, leaving **`12,288` orphaned `wkv_b.bias` params** (`grad=None` every step!). **12 config fields** are dead, so AdamW silently falls back to `beta2=0.999` instead of `0.95`. | Enforces strict `FishConfig._check()` validation, zero linear biases across all layers, and unified `Muon` + `BatchedMuon` + `AdamW(betas=(0.9, 0.95), wd=0.1 on ≥2D)`. |
| **Systems / Perf** | `model.py` (L303–326) | Python `for expert_idx in range(8)` + `if expert_mask.any()` causes **48 CUDA/MPS syncs/forward** (`8.1×` slower than iso-FLOP dense). | Eliminated Python loops with Flash SDPA, `fla-core` Triton Gated DeltaNet, `Liger` Fused Linear CE, `torch.compile`, and a zero-host-sync `F.grouped_mm` MoE branch (`sort` + `torch.searchsorted`). |
| **Inference Safety** | `model.py` (L142, L404, L415) | `reset_kv_cache()` is missing on `TransformerBlock`/`MultiHeadAttention` (and uncalled in `generate_text()`); square `(seqlen, seqlen)` causal mask breaks chunked prefill when `start_pos > 0`; cache pre-allocates `batch_size=24` with no `end_pos <= max_seq_len` guard. | Replaced with hybrid `FishCache` (constant `fp32` DeltaNet state + 25%-layer dynamic KV cache, verified to `3.72e-5` equivalence on trained `fish_s` weights and `3.65×` smaller at `16k`). |
| **Data / Runtime** | `utils.py` (L36, L236), `inference.py` (L1), `train_moe.py` (L9–10, L75, L87) | Off-by-one `TextTokenDataset` (`(len-seq_len)//stride + 1` truncates last target `y`); script-split import/arg typos (`demo_interface`, missing `set_seed`, `setup_muon_optimizer` import path, missing `cache` arg, `autocast` `device_type`, `return_aux_loss` typo). | Built `fishGPT` from day one as a tested Python package with **`317` passing `pytest` tests** plus **`3e-6` 24-layer reference parity** against official `Qwen/Qwen3.5-0.8B` weights. |

---

## 7. Evaluation & Future Experiments → [`fishGPT`](https://github.com/Thomasche69/fishgpt)

Every quantitative limitation diagnosed in `SmallLLM` directly shaped the architecture, scaling budgets, and post-training pipeline of **[`fishGPT`](https://github.com/Thomasche69/fishgpt)**—evolving from pure-attention MLA/MoE to a **Qwen3.5-exact 3:1 Hybrid Gated DeltaNet + Gated Attention** design:

| Limitation Diagnosed in SmallLLM (v1) | How It Was Addressed in [`fishGPT`](https://github.com/Thomasche69/fishgpt) |
| :--- | :--- |
| **1. Scale & LM-Head FLOP Tax** (`d_model=384` puts `34.8%` of forward FLOPs into the `49k` LM head; narrow `d_model` limits hardware utilization) | Scaled first to **`fish_s` (`87.5M`, `d=512`, `12L`, shipped)** and next to dense **`fish_l` (`465.4M`, `d=1024`, `20L`, in development)**, placing **`89.2%` of weights inside the transformer trunk** and pairing SmolLM2's `49k` vocab with `Liger` Fused Linear CE. |
| **2. Chinchilla Undertraining & Expert Starvation** (`200M` tokens = `0.22×` active-param optimal; each expert saw only `~50M` tokens, causing inference repetition) | Trained **`fish_s` on `4.43B` tokens (`50.6× N`, `2.53×` Chinchilla)** and prepared a verified **`15.94B`-token 4-source v2 corpus** (`47.2%` FineWeb-Edu, `23.8%` Cosmopedia-v2, `17.1%` FineMath-4plus, `11.9%` OPC-Code) + `~4B` anneal for dense **`fish_l` (`34–43× N`)**. |
| **3. Hardware Utilization Bottlenecks** (`8.1×` Python MoE loop latency from 48 syncs; `2×` dense attention FLOPs vs. FlashAttention) | Replaced 75% of attention layers with constant-state `fla-core` Triton **Gated DeltaNet** (`296.7 → 262.8 tok/s` across `24×` context on Apple M4 Pro MPS) and Flash SDPA on the remaining 25%, plus full `torch.compile` capture (`30.6k tok/s` on L4) and zero-sync `F.grouped_mm` in the optional MoE branch. |
| **4. Controlled Verification & Optimizer Discipline** (SmallLLM's local ablation used a single seed on a 2L slice; unverified custom attention wiring) | Verified `FishGPT` to **`3e-6` worst relative diff** across all 24 layers vs. `Qwen/Qwen3.5-0.8B` (and empirically settled Qwen's undocumented MTP wiring across an 8-way sweep), using PyTorch `Muon` (`match_rms_adamw`) + `AdamW` (`wd=0.1` on ≥2D weights, `betas=(0.9, 0.95)`) and `BatchedMuon` (`0.00e+00` CPU parity). |
| **5. Standardized Evaluation & Post-Training** (SmallLLM evaluated only validation perplexity/next-token accuracy plus qualitative prompts; base pretraining only) | Shipped Stage 2 assistant-masked **`smol-smoltalk` Chat SFT on `fish_s`** (`eval_loss = 1.2821` / `PPL 3.60`) with local Gradio serving, cross-domain probes (`MBPP`, `GSM8K`, `SciQ`), and a 4-stage **`fish_l`** post-training plan (`4k` ABF anneal → `SmolTalk2` + `4,027` verified 0-CU `Muse Glimmer 1.5` traces → on-policy APO-zero/SimPO → `lm-eval-harness` / `evalplus`). |

> [!NOTE]
> **Archival Note:** `SmallLLM` is preserved in its original v1 repository state ([github.com/Thomasche69/SmallLLM](https://github.com/Thomasche69/SmallLLM/tree/main)) as the documented precursor and engineering baseline for **[`fishGPT`](https://github.com/Thomasche69/fishgpt)**. See the live [`fishGPT` repository](https://github.com/Thomasche69/fishgpt) for the trained `fish_s` evaluation, 72-head DeltaNet mechanistic analysis, and `fish_l` (`465.4M` dense) training strategy.
