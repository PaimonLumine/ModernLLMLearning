# MiniMax — MiniMax-01 (Lightning Attention), MiniMax-M3 (Sparse Attention)

> **Module 3.5 ⭐** · MiniMax's two flagship generations take two *different* routes to
> long-context efficiency. **MiniMax-01** (2025) uses **Lightning Attention** (a linear-attention
> + softmax hybrid) for `O(T)` compute. **MiniMax-M3** (2026) pivots to **MiniMax Sparse Attention
> (MSA)** — a *blockwise sparse* attention on top of GQA, with an Index Branch that selects
> top-k KV blocks per group. The pivot is itself instructive: MiniMax tried linear attention
> first, then moved to sparse softmax attention for M3.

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
