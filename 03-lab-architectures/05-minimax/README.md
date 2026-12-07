# MiniMax — MiniMax-01 (Lightning Attention), MiniMax-M3 (MSA), MiniMax-M4 (MSA2)

> **Module 3.5 ⭐** · MiniMax's three flagship generations take three *different* routes to
> long-context efficiency. **MiniMax-01** (2025) uses **Lightning Attention** (a linear-attention
> + softmax hybrid) for `O(T)` compute. **MiniMax-M3** (2026) pivots to **MiniMax Sparse Attention
> (MSA)** — a *blockwise sparse* attention on top of GQA, with an Index Branch that selects
> top-k KV blocks per group. **MiniMax-M4** (2026) scales MSA into **MSA2**: MQA-shared KV,
> 16-token blocks, a compressed multi-head indexer, and indexer *lookahead*, plus **MFlashKV**
> SSD offload and a **scale-out-then-scale-in** RL recipe. The sequence is instructive: MiniMax
> tried linear attention first, moved to sparse softmax for M3, then made sparse attention
> hardware-co-designed for M4.

**Papers (local in `./papers/`):**
- MiniMax — *MiniMax-01: Scaling Foundation Models with Lightning Attention*, 2025.
  ArXiv [2501.08313](https://arxiv.org/abs/2501.08313)
  Local: [`papers/minimax2025-minimax-01-scaling-foundation-models-with-lightning-attention.pdf`](./papers/minimax2025-minimax-01-scaling-foundation-models-with-lightning-attention.pdf)
- MiniMax — *MiniMax Sparse Attention*, 2026. ArXiv
  [2606.13392](https://arxiv.org/abs/2606.13392)
  Local: [`papers/minimax2026-minimax-sparse-attention.pdf`](./papers/minimax2026-minimax-sparse-attention.pdf)
  *(This paper describes MSA, the attention mechanism in the released MiniMax-M3 model; per the
  abstract, "A production-grade natively multimodal model powered by MSA has been publicly
  released at huggingface.co/MiniMaxAI/MiniMax-M3." There is no separate "MiniMax-M3 technical
  report" on arXiv — MSA is the published paper for M3's architecture.)*
- MiniMax — *MiniMax-M4: Scaling Model Intelligence Under Compute Constraints*, 2026.
  Technical report (no arXiv ID printed on the PDF; treated as the primary source).
  Local: [`papers/minimax2026-minimax-m4-scaling-intelligence-under-compute-constraints.pdf`](./papers/minimax2026-minimax-m4-scaling-intelligence-under-compute-constraints.pdf)

**Diagram:** [`minimax-lightning-attention.svg`](../../assets/svg/minimax-lightning-attention.svg)

---

## TL;DR

Softmax attention (1.1) is `softmax(QKᵀ)V` — the `T×T` matrix is intrinsic. **Linear attention**
rewrites this as `φ(Q)·(φ(K)ᵀ·V)`; because matrix multiplication is *associative*, you can compute
the inner term `φ(K)ᵀ·V` as a **running recurrent state** of fixed size `d×d`, then multiply each
query by it. No `T×T` matrix ever forms → `O(T·d²)` compute (linear in `T`) and `O(d²)` decode
memory (fixed, no growing KV cache). **Lightning Attention** is MiniMax's hardware-efficient
tiled kernel for this. MiniMax-01 uses it for 7 of every 8 attention layers, with one softmax
attention layer per 8 for exact retrieval, in a 456B-total / 45.9B-active MoE. Result: handles
**1M–4M token context** cheaply, where a pure-Transformer would be uneconomic.

## The problem before / what it accomplished

Linear attention and linearized attention variants (Katharopoulos 2020, Performer, RWKV) had
existed for years but couldn't match softmax attention on language quality — the `φ` kernel
loses softmax's sharp, data-dependent weighting. The hybrid idea (interleave linear with
softmax, 2.6) was validated by Jamba and others at small scale. MiniMax-01's contribution is
showing this works at **flagship scale** (456B MoE, 1M+ context, competitive with
same-class Transformers) with a *specific, fast* linear-attention kernel (Lightning Attention).

This matters because long context is exactly where softmax attention's quadratic wall bites
hardest, and where the fixed-state linear alternative pays off most.

## How it works

### Linear attention — the associativity trick

Softmax attention:
$$O = \text{softmax}(QK^\top / \sqrt{d}) \cdot V$$
This *requires* forming `S = QK^\top ∈ ℝ^{T×T}` first, because the softmax is row-wise over `S`.

Linear attention **replaces softmax with a kernel feature map** `φ`:
$$O = \phi(Q) \cdot (\phi(K)^\top V)$$

Here there is no row-wise nonlinearity tying the tokens together — it's just three matrix
products. And because matrix multiplication is **associative**, you can choose the grouping:

$$\underbrace{(\phi(Q) \cdot \phi(K)^\top)}_{T \times T,\ \text{don't do this}} \cdot V
\quad\longleftrightarrow\quad
\phi(Q) \cdot \underbrace{(\phi(K)^\top \cdot V)}_{d \times d,\ \text{fixed size}}$$

Compute the **right** grouping: maintain a running state `S_t = S_{t-1} + φ(k_t)·v_tᵀ` (size
`d×d`, fixed — does *not* grow with `T`), then each output is `o_t = φ(q_t)·S_t`. No `T×T`
matrix. Compute is `O(T·d²)` (linear in `T`), decode memory is `O(d²)` (fixed — *no KV cache*).

This is structurally identical to a recurrent state-space model (2.6) — and indeed linear
attention and SSMs are now understood to be the same family (the "linear RNN" view). The
difference is framing and kernel.

### The `φ` kernel — what you lose

Softmax's `exp(·)` is what makes attention sharp and content-dependent: a query strongly
attends to its best-matching key. Replacing `exp` with a cheap `φ` (e.g. `elu(x)+1`, or a
learned per-head feature map) loses that sharpness — the "attention" becomes a soft, nearly-uniform
weighted average modulated by the feature map. Per-layer quality drops.

This is *why* pure linear attention loses to softmax on retrieval tasks, and *why* MiniMax-01
hybridizes: use linear attention for the cheap bulk (long-range mixing, where the exact
attention pattern matters less), and drop in a softmax attention layer every 8th position to
provide the exact-recall path.

### Lightning Attention — the kernel

The naive linear-attention recurrence is sequential. Lightning Attention is a **tiled,
hardware-efficient** kernel (analogous to FlashAttention's tiling, 2.4) that:
- keeps the recurrent state `S` in SRAM,
- fuses the `φ` projections and the state update into one kernel,
- uses a chunked / prefix-scan formulation to parallelize across `T` during training.

This makes linear attention train at ~FlashAttention throughput and decode at
fixed-memory cost. Without this kernel, linear attention is too slow in practice despite its
asymptotic advantage — the kernel is the contribution that makes the idea deployable.

### The MiniMax-01 hybrid layout

The 80-layer (per the report) stack interleaves:

```
[Lightning Attn ×7] [Softmax Attn ×1]  repeated
```

So 7/8 = 87.5% of attention layers are linear (cheap, fixed-memory), 1/8 = 12.5% are softmax
(exact, KV-cached). Combined with an MoE FFN (2.5), the model is 456B total / 45.9B active.
This is the same "mostly-linear + periodic softmax" template as Nemotron-H (3.4, SSM-based)
and GLM-4.5 (3.6); MiniMax's distinguishing choice is *linear attention* specifically (vs.
Mamba's selective SSM).

### Why this matters for long context

At `T = 1M`:
- Pure softmax Transformer: `T×T` is `10¹²` entries (FlashAttention helps but compute is still
  `O(T²)`), and KV cache is ~hundreds of GB.
- MiniMax-01: 87.5% of layers are `O(T)` compute and fixed `O(d²)` memory; only the 12.5%
  softmax layers carry a KV cache. The model can actually *serve* million-token context.

## Architecture diff

| Aspect | Softmax-Transformer (e.g. Llama-3) | **MiniMax-01** |
|---|---|---|
| Attention | softmax (GQA), all layers | **Lightning (linear) ×7 + softmax ×1, per group of 8** |
| Compute (per attn layer) | `O(T²·d)` | `O(T·d²)` (linear layers) |
| Decode memory | `O(T)` KV cache (all layers) | `O(d²)` fixed (linear) + `O(T)` (softmax only, 12.5%) |
| FFN | dense / MoE | MoE (shared + routed, 2.5) |
| Context served | 128k typical | **1M–4M** |
| Total / active | (varies) | 456B / 45.9B |

---

## MiniMax-M3 — MiniMax Sparse Attention (MSA)

> Source: abstract of [2606.13392](https://arxiv.org/abs/2606.13392) (read in full before
> writing). This is the published paper for M3's architecture; per the abstract, the M3 model
> itself is released at `huggingface.co/MiniMaxAI/MiniMax-M3`.

### The pivot (why M3 is architecturally significant)

MiniMax-01 (above) bet on **linear attention** (Lightning Attention) for `O(T)` compute. **M3
pivots to blockwise sparse softmax attention (MSA)** — a different point in the efficient-attention
design space. Where MiniMax-01 replaced the attention *kernel* (linear instead of softmax), M3
keeps softmax attention but makes it **sparse** (only attend to selected blocks). This is the
same goal (cheap long-context) via a different mechanism, and the pivot is itself a data point:
linear attention had tradeoffs (cf. 2.6 — weaker exact recall) that sparse softmax may avoid.

### What it accomplished (per the abstract)

- MSA is "a blockwise sparse attention built upon Grouped Query Attention (GQA)" — so it layers
  sparsity on top of the GQA base (2.4), composing the two efficiency axes.
- Concrete efficiency: "On a 109B-parameter model with native multimodal training, MSA performs
  on par with GQA while **reducing per-token attention compute by 28.4× at 1M context**."
- With the co-designed kernel: "**14.2× prefill and 7.6× decoding wall-clock speedups on H800**."
- The released MiniMax-M3 is "a production-grade natively multimodal model."
- Inference kernel open-sourced at `github.com/MiniMax-AI/MSA`.

### How it works (per the abstract)

MSA has a **two-branch** design:

1. **Index Branch** — "A lightweight Index Branch scores key-value blocks and independently
   selects a Top-k subset for each GQA group, enabling group-specific sparse retrieval while
   maintaining efficient block-level execution." So: a small scorer looks at the KV blocks and,
   *per GQA group*, picks which blocks matter for this query. Different GQA groups can select
   different blocks — "group-specific sparse retrieval" — which is finer-grained than a single
   shared sparsity pattern.
2. **Main Branch** — "then performs exact block-sparse attention over only the selected blocks."
   So the actual attention computation is standard softmax attention, but restricted to the
   Index-Branch-selected blocks. "Exact" matters: within a selected block, attention is full
   (no approximation), so retrieval quality is preserved — only *which blocks* are attended to
   is sparse.

The abstract emphasizes a design philosophy: "Designed around a principle of simplicity and
scalability, MSA is deliberately streamlined, making it straightforward to deploy efficiently
across a broad range of GPUs." And the kernel co-design: "exp-free Top-k selection and
KV-outer sparse attention to improve tensor-core utilization under block-granular access."
"exp-free Top-k" means the Index Branch avoids exponentials (softmax) in its selection — likely
a linear/dot-product scorer — for kernel efficiency; "KV-outer" is a memory-layout choice for
the sparse attention matmul.

### Architecture diff (MiniMax-01 → M3)

| Aspect | MiniMax-01 (2025) | **MiniMax-M3 (2026)** |
|---|---|---|
| Efficient-attention mechanism | **Lightning Attention** (linear attention) + softmax hybrid | **MSA** (blockwise *sparse softmax*) |
| Base | custom linear-attn + MLA | **GQA** (standard) + sparse selection on top |
| Sparsity type | none (linear = full but compressed state) | **block-sparse** (top-k KV blocks per group) |
| Retrieval quality | weaker (linear-attn limitation, 2.6) | **exact within selected blocks** |
| Reported speedup at 1M ctx | 6× decode (vs full MLA) | **28.4× compute, 7.6× decode wall-clock (vs GQA)** |
| Multimodal | text | **natively multimodal** |

### Where it sits in the curriculum

M3 is MiniMax's entry in the 2026 **sparse-attention** wave (distinct from the 2025
linear/hybrid-attention wave). It sits alongside:
- **DeepSeek-V4's CSA+HCA** (3.1) — also a hybrid of sparse/compressed attention for 1M context.
- **DeepSeek-V3.2's DSA** (3.1) — the earlier sparse-attention entry.

The 2026 pattern: **blockwise sparse softmax attention** (keep exact attention where it matters,
skip blocks that don't) is displacing the 2025 linear-attention bet for million-token context.
MSA's "Index Branch selects blocks, Main Branch attends exactly to them" is a clean, deployable
instance of this, and MiniMax's pivot from linear (M-01) to sparse (M3) is the clearest
within-lab evidence of the shift.

---

## MiniMax-M4 — MSA2, MFlashKV, and RL at 2.74T

> **Source.** The MiniMax-M4 technical report (78 pages, read in full; no arXiv ID is printed on
> the PDF). Every claim below is attributed to the report. Benchmark and throughput numbers are
> **lab-reported**, not independently reproduced.

### What it accomplished (per the report)

- An **open-weight, natively multimodal MoE** with **2.74T total parameters, 66B active per
  token, and a 1M-token context window**.
- The report claims M4 "sets a new open-weight state of the art across six core agentic
  benchmarks" (FrontierCode-AA 2.0, Code Arena WebDev, Agent Arena, Posttrain Bench v1.2,
  Finance Agent v2.1, Design Arena HTML) while "closely approaching frontier proprietary models
  and surpassing them in certain domains" (Figure 1).
- The efficiency headline is hardware co-design: on a **Huawei Ascend 950DT**, with **0.50×
  GB300's HBM capacity/bandwidth and 0.13× its FP4 peak**, the report measures **1,589 tps per
  chip at 100 tps per user**, matching GB300 peers and beating all GB200 baselines in its
  evaluated configurations. (NVIDIA comparison data are sourced by the report from SemiAnalysis
  InferenceX.)
- Training is framed as a **model–system–hardware co-design** across heterogeneous accelerators,
  including Chinese silicon (Zhenwu M890, Ascend 950DT), rather than a single-vendor cluster.

### MSA2 — the four changes over MSA

M4 uses **MiniMax Sparse Attention 2 (MSA2) in all attention layers**. It keeps MSA's two-branch
design — a lightweight **Index Branch** selects top-k KV blocks per query, and a **Main Branch**
computes exact softmax attention over only the selected tokens — and changes four things:

1. **Shared-KV MQA with rotary-free values.** The Main Branch uses **128 query heads sharing one
   KV head** (`H_q=128`, `H_kv=1`), caching a single shared vector `c_j ∈ ℝ^256` per layer for
   both key and value. RoPE is applied to **64 of the 256 dimensions**; the value is the
   **192-dimensional non-rotary subspace** `c_N`, while the key keeps the full 256-dimensional
   vector `[R_j c_R ; c_N]`.
   - Why the rotary-free value matters: if the value reused the rotated vector, attention output
     would inherit absolute position. DeepSeek-V4 cancels this with VO-RoPE (inverse-rotating the
     output rotary subspace), but the report argues that cancellation is exact only in exact
     arithmetic — BF16/FP8 rounding with outlier channels causes irreversible error, especially
     on self-attended positions. Restricting `v` to the non-rotary dimensions avoids the inverse
     rotation entirely while keeping the full key.
   - Effect: **4× smaller per-token KV footprint than MSA**, and much higher kernel arithmetic
     intensity (128 query heads amortize each KV read).
2. **Fine-grained block-sparse attention.** The context is split into contiguous blocks of
   **`B_k=16` tokens**, and each query selects **`k=128` blocks**, preserving a **2,048-token
   attention budget**. MSA used large blocks (`B_k=128`, `k=16`); MSA2's shared-KV MQA makes
   compute density independent of block size, so it can use **8× finer selection granularity**
   to capture dispersed relevant tokens. The 16-token block is also deliberately aligned with
   storage: at 256 head dims and 8-bit KV, one block is exactly a **4 KiB SSD page**.
3. **Compressed multi-head indexer.** All 128 query heads share one block selection, so the Index
   Branch uses **16 index query heads** with a **single shared index key head** (`d_I=128`).
   Every **4 consecutive index keys** are pooled into one representative key by a learned
   per-layer query (a softmax-weighted sum), cutting indexer computation and index-key cache
   **4×**. Blocks are scored by the max dot product over index heads and compressed windows; the
   first block and local blocks are always included. The Index Branch is detached from the
   backbone and trained with a KL loss that aligns each index head with the average attention
   distribution of its group of **8 query heads**.
4. **Indexer lookahead.** To move index scoring and KV-block transfer off the decode critical
   path, MSA2 computes the block selection for layer `n` at layer **`n−2`**, tapping the
   pre-MoE residual stream `x'_{n−2}`. That gives a scheduling window of **two MoE blocks and one
   attention block** to overlap the indexer with expert-parallel communication and asynchronously
   prefetch selected KV from host memory or SSD. The first two layers select on their own inputs
   on the critical path.

The report measures MSA2's attention-kernel throughput relative to MSA (attention kernels only,
excluding indexer and TopK): **3.98× BF16 forward, 1.54× BF16 backward, 4.48× FP8 prefill, and
8.00× FP8 decode**.

### MFlashKV — KV cache on SSD

Even a compact KV representation is not enough for long-horizon agents: multi-turn sessions must
retain complete histories while sparse selections keep changing. **MFlashKV** is the report's
model–storage co-design:

- Complete histories live on **local or remote SSDs**; HBM holds only active sessions' compressed
  indices, pinned sink/local blocks, and a cache of historical KV.
- MSA2's **lookahead selections plan the reads before the target-layer attention**: the planner
  deduplicates selections across query positions, resolves cache hits, and reserves HBM slots for
  missing historical blocks. Prefill selections warm the decode cache.
- A **GPU-driven asynchronous I/O** path uses a submission kernel (issues planned reads and
  returns) plus a separate completion kernel (validates completion and establishes visibility in
  the reserved HBM slots) — no continuously resident I/O-polling kernel. Reads overlap preceding
  computation; attention starts only once all selected blocks are ready.
- Because the 16-token block is page-aligned, SSD reads avoid read amplification. The report
  defers full cache-management and I/O-protocol details to a companion **MFlashKV** paper.

### The rest of the M4 stack (per the report)

- **Vision.** A **631M-parameter, 32-layer MiniMax ViT** with **3D RoPE** (26 rotary dims per
  temporal/height/width axis), `2×14×14` spatio-temporal patches, **2-frame temporal merging**
  at the encoder input and **2×2 spatial merging** at the output: **4× token reduction for
  images, 8× for video frame pairs**. It is trained jointly with the LLM from the start of
  pretraining.
- **MoE.** 68 layers (first 4 dense), hidden size **7,168**; each MoE layer has **384 routed
  experts with top-4 routing + 1 shared expert**, expert intermediate size **5,120**. Load
  balancing is **modality-separated**: text tokens use bias-based stateful balancing, while
  visual tokens use **block-wise expert-choice routing** to prevent visual-token similarity from
  creating expert hotspots and to avoid causal leakage.
- **Optimizer.** **Muon** for all 2-D matrix parameters except embeddings, LM head, and ViT
  (those use AdamW). The report adapts update scaling to `0.2·√max(m,n)`, splits QKV/MLP/MTP
  matrices at semantic boundaries, combines Muon with per-head **QK-Norm**, and introduces a
  **10-step Newton–Schulz schedule** that maps singular values as small as `10⁻⁵` close to 1.
- **Quantization-aware training (QAT).** Starting at the 1M-token mid-training stage and running
  through SFT and RL: block-scaled **FP4** for routed-expert linears, **FP8** for attention
  projections and shared-expert linears, **FP4** for indexer queries/keys. Training forward
  passes, RL rollouts, and deployment share the same quantization scheme.
- **Draft model.** A single MTP module is trained jointly with the main model, then replaced by a
  **five-layer dense DSpark draft model** trained from the 1M-context stage through post-training.
  Following DeepSeek-V4.1-Flash, DSpark gradients are **not** backpropagated into the main model.
- **Position encoding.** Unified 1D RoPE across text and visual tokens, extended with **YaRN**;
  M4 omits YaRN's attention-temperature scaling because the number of tokens selected by MSA2
  does not grow with sequence length.

### Training recipe — scale out, then scale in

- **Pre-training** at 24K context on a multimodal corpus (web, books, papers, PDFs, code, video,
  domain-specific visual data), with image-aware filtering/dedup/relevance scoring.
- **Mid-training** in three stages: **24K → 192K → 1M** context, introducing agentic trajectories
  at scale, then **SFT** on a trajectory-dominated mixture. The report says mid-training and RL
  consume **20% and 21% of the pre-training compute budget**, respectively, with no loss spikes.
- **Post-training** uses a **scale-out-then-scale-in** strategy:
  - **Scale out:** train **28 domain-specialized RL experts in parallel** across multiple
    clusters, covering coding, cowork, computer-use, design, RSI, cyber, and more.
  - **Scale in:** consolidate them into one model via **multi-teacher on-policy distillation
    (MOPD)**. The student samples on-policy trajectories; the domain expert scores the *same*
    tokens under the same context; the clipped expert–student log-probability gap becomes a dense
    token-level advantage optimized with CISPO. No expert rollouts or full-vocabulary logits are
    needed. The report lowers Muon's momentum coefficient from `0.95` to `0.80` for MOPD
    stability (measured 100-step noise displacement ratio `0.464×`, vs `0.466×` predicted).
  - **Data:** **MSynth** synthesizes verifiable tasks as standardized **`(Query, World,
    Verifier)`** triplets in Harbor format, with a **Mill** `Author → Solver → Reviewer` loop
    that reduces false negatives and reward-hacking false positives. Three targeted pipelines
    mine weak categories, online failure patterns, and opt-in workspace snapshots.
  - **Infrastructure:** **Forge** handles million-token multi-turn rollouts, 28 experts,
    in-place prefill/decode hot-switching, Fast MegaEngine long-tail decoding, and delta-based
    expert hot-switching. M4 is trained to operate at **five explicit reasoning effort levels**
    (`low`, `medium`, `high`, `xhigh`, `max`).

### Architecture diff (M3 → M4)

| Aspect | **MiniMax-M3 (2026)** | **MiniMax-M4 (2026)** |
|---|---|---|
| Attention | MSA: block-sparse softmax on GQA; Index Branch per GQA group | **MSA2**: two-branch block-sparse, now **shared-KV MQA** (128 Q : 1 KV) |
| Block / budget | large blocks (`B_k=128`, `k=16`) | **`B_k=16`, `k=128`** (2,048-token budget, 8× finer) |
| KV representation | GQA KV per group | **one shared 256-d vector/layer; values use 192 non-rotary dims** |
| Indexer | group-specific selection | **16 index heads, 4× key compression, indexer lookahead `n−2`** |
| KV storage | HBM | **MFlashKV: SSD/host-backed history, GPU-driven async I/O** |
| Scale | 109B (MSA paper's test model) | **2.74T total / 66B active**, 1M context |
| Multimodality | natively multimodal | **natively multimodal** (631M ViT, 3D RoPE, 4×/8× token compression) |
| Optimization | — | **Muon + QK-Norm + 10-step Newton–Schulz** |
| Precision | — | **QAT: FP4 routed experts, FP8 attention/shared experts** |
| Post-training | — | **28 domain RL experts → MOPD consolidation** |

### Where it sits in the curriculum

M4 is the clearest 2026 example of the **sparse-attention + KV-compression + serving co-design**
convergence. It sits alongside:

- **DeepSeek-V4.1-Flash (3.1)** — also compresses KV along the layer dimension (CSA2 cross-layer
  reuse) and pushes FP4 KV caching, but via a causal encoder–decoder rather than MSA2.
- **Qwen4 (3.3)** — also hybridizes cheap attention (Gated DeltaNet) with sparse attention
  (Qwen Sparse Attention) and adds n-gram embeddings.
- **DeepSeek-V4 (3.1)** — MSA2 explicitly compares its kernel against V4-Pro's CSA and V4's
  VO-RoPE value handling.

The 2026 pattern is no longer just "make attention sparse." It is **co-design the sparse pattern
with the memory hierarchy**: block size chosen for SSD pages, index lookahead chosen to hide
prefetch latency, KV precision chosen for HBM capacity, and RL infrastructure chosen to keep a
2.7T model's post-training fed with verifiable tasks.

### Reproduction / verification notes

- M4 is described as **open-weight**; the report does not print an arXiv ID, so this module treats
  the PDF as the primary source (not an abstract-verified arXiv paper).
- Throughput claims are **hardware- and configuration-specific** (Ascend 950DT, Zhenwu M890). The
  NVIDIA peer numbers are sourced by the report from SemiAnalysis InferenceX, not measured by
  MiniMax.
- The report's own limitations section is unusually candid: a remaining gap to frontier
  proprietary models; reasoning-effort/token allocation still imperfect; real-world computer use
  slower than human operation on routine tasks; limited realism in code-driven 3D/video; early
  stage scientific coverage; and **expert consolidation does not always match the best expert's
  performance or token efficiency**.
- MSA2's quality claims (sparse selection preserving long-context retrieval) are lab-reported;
  the report notes that selection errors in sparse attention and approximate replay remain
  robustness boundaries to characterize further (the same caveat DeepSeek raises for CSA2).

## Why it mattered / legacy

- **The production-scale proof for linear attention.** Linear attention had been "promising but
  not quite there" for years; MiniMax-01 shows it can ship in a frontier-class model with
  multi-million-token context. This validates the broader hybrid thesis (2.6) at scale.
- **Linear attention ≈ SSM ≈ linear RNN — unification.** The recognition that linear attention,
  selective SSMs (Mamba), and linear RNNs (RWKV) are facets of the same family is a 2024
  intellectual consolidation. MiniMax-01 (linear attention) and Nemotron-H (Mamba) are thus
  *the same architectural idea* with different kernels.
- **The "mostly linear + periodic softmax" template** is now a recognizable 2025 design pattern,
  shared by MiniMax-01, Nemotron-H, GLM-4.5 (partial), and Jamba. If a 2025 model advertises
  "linear attention" or "hybrid" and very long context, this is the family.
- **M4 shows that efficient attention is now a memory-hierarchy problem, not just a FLOP-count
  problem.** MSA2's 16-token blocks are chosen to match a 4 KiB SSD page; the indexer lookahead
  exists to hide SSD prefetch latency; MFlashKV keeps cold history off HBM; and QAT matches the
  FP4/FP8 precision actually used at serving time. The attention math and the storage system are
  designed together — the 2026 successor to "just use FlashAttention."

## Reproduction / verification notes

- MiniMax-01 (Text-01) is **open weights**; capabilities and the long-context claims are
  verifiable directly. The 4M-context claim is the most aggressive — verify on your own
  needle-in-haystack workload before relying on it.
- Linear attention's per-layer quality drop vs softmax reproduces in ablations; the hybrid's
  recovery of quality via periodic softmax layers also reproduces. The specific 7:1 ratio is a
  tuned recipe, not a universal optimum.
- Lightning Attention's speed claims are hardware-specific; the asymptotic `O(T)` advantage is
  real but the constant factors matter at practical `T`.

## Figures

- [`minimax-lightning-attention.svg`](../../assets/svg/minimax-lightning-attention.svg) — softmax
  vs linear attention (the associativity trick), the `φ` kernel, the Lightning Attention kernel
  note, and the hybrid stack layout.

## Related in this repo

- The hybrid family: [Mamba/SSM (2.6)](../../02-architecture-innovations/06-alternative-architectures/),
  [Nemotron-H (3.4)](../03-nvidia/), [GLM-4.5 (3.6)](../06-glm/).
- The attention it linearizes: [Attention (1.1)](../../01-foundations/01-attention-is-all-you-need/),
  [FlashAttention (2.4)](../../02-architecture-innovations/03-attention-efficiency/).
- The MoE FFN it pairs with: [MoE (2.5)](../../02-architecture-innovations/05-mixture-of-experts/).
- M4's KV-compression peers: [DeepSeek-V4.1-Flash (3.1)](../02-deepseek/) (CED + CSA2 + FP4 KV)
  and [Qwen4 (3.3)](../04-qwen/) (Gated DeltaNet + Qwen Sparse Attention + n-gram embedding).
