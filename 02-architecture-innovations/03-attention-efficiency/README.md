# Attention Efficiency — FlashAttention, MQA, GQA

> **Module 2.4 ⭐** · Two independent lines of work that together made long-context LLMs feasible:
> **MQA/GQA** shrink the KV cache (memory), **FlashAttention** fuses the attention kernel
> (bandwidth). Every Phase-3 model uses both.

**Papers (local in `./papers/`):**
- Shazeer — *Fast Transformer Decoding: One Write-Head is All You Need*, 2019. ArXiv
  [1911.02150](https://arxiv.org/abs/1911.02150)  *(MQA)*
- Ainslie, Lee-Thorp, de Jong, Zemlyanskiy, Lebrón, Sanghai — *GQA: Training Generalized
  Multi-Query Transformer Models from Multi-Head Checkpoints*, EMNLP 2023. ArXiv
  [2305.13245](https://arxiv.org/abs/2305.13245)
- Dao, Fu, Ermon, Rudra, Ré — *FlashAttention: Fast and Memory-Efficient Exact Attention with
  IO-Awareness*, NeurIPS 2022. ArXiv [2205.14135](https://arxiv.org/abs/2205.14135)
- Dao — *FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning*, 2023.
  ArXiv [2307.08691](https://arxiv.org/abs/2307.08691)

![diagram](../../assets/svg/attention-efficiency.svg)

---

## TL;DR

Two bottlenecks limit attention at long context, and they have different fixes:

1. **KV-cache memory** (decode-time). At step `t`, you store `K_{1:t}, V_{1:t}` for every head.
   This is `O(T · d_kv · n_heads)` and dominates GPU memory at long context. **MQA** (Shazeer
   2019): all query heads share *one* K/V head → `n_heads`× memory cut, small quality loss.
   **GQA** (Ainslie 2023): share K/V across *groups* of query heads → interpolates between MHA and
   MQA, **matches MHA quality at a fraction of the memory**. GQA is the universal 2023+ default.

2. **HBM bandwidth** (training and decode). Naive attention writes the `T×T` score matrix to
   GPU main memory (HBM) and reads it back for the softmax — at `T=128k`, that's tens of GB per
   head. **FlashAttention** (Dao 2022) fuses the whole `softmax(QKᵀ)V` into one kernel that never
   materializes `T×T` in HBM, using **tiling** and an **online softmax**. Same math, exact result,
   5–10× faster. FA-2 (2023) and FA-3 (2024) refined it.

## The problem before

By 2019–2022 two things were breaking:

- **Decode memory.** GPT-2/3 used full MHA (`n_kv_heads = n_heads`). At 32 heads, `d_kv=128`,
  `T=2048`, the KV cache is ~100 MB per layer — fine at 2k context, but it scales linearly with
  `T`, so 128k context means 6+ GB per layer, hundreds of GB per model. The model fits; the cache
  doesn't.
- **Training speed.** The `T×T` attention matrix is `O(T²)` memory and `O(T²·d)` HBM traffic.
  Doubling context quadruples the cost, mostly in *memory bandwidth* (reading/writing `T×T`),
  not FLOPs. GPUs were increasingly FLOP-rich but bandwidth-poor, so attention was
  bandwidth-bound and underutilizing the hardware.

## What it accomplished

### MQA (Shazeer 2019)
- Showed you can share one K/V head across all query heads with "small" quality degradation, and
  a ~`n_heads`× KV-cache reduction. Used in PaLM, Falcon, StarCoder.
- The catch: the quality drop is real, and at the time it wasn't clear how to *get* an MQA model
  without training from scratch.

### GQA (Ainslie 2023)
- Generalized MQA: instead of 1 KV head, use `n_kv_heads` ∈ `[1, n_heads]`. At `n_kv_heads=1`
  it's MQA; at `n_kv_heads=n_heads` it's MHA. **In between, you get most of the memory savings
  with essentially no quality loss.**
- Crucially: showed you can **uptrain** — take an existing MHA checkpoint, average its K/V heads
  into groups, and continue pretraining for a small fraction of the original cost. This is how
  Llama-2-70B became GQA cheaply, and why GQA spread instantly.
- **GQA is the default.** Llama-2/3, Mistral, Qwen2, DeepSeek (the softmax-attention part),
  Gemma, … all use it.

### FlashAttention (Dao 2022, 2023)
- Delivered **exact** attention (no approximation — same bit-for-bit result as naive, modulo
  floating-point), 5–10× faster, with much lower memory.
- The enabler of the long-context era: training on 8k–32k+ context became affordable, and
  decoding at 100k+ context became possible.
- FA-2 (2023): better GPU work partitioning, ~2× over FA-1. FA-3 (2024): FP8 and async
  pipelining, another ~2×. Each generation roughly doubled real-world attention throughput.

## How it works

### Part 1 — MQA / GQA: sharing K/V heads

Recall (1.0, 1.1) that MHA computes `n_heads` parallel attentions, each with its own
`d_k`-wide `Q_h, K_h, V_h`. The K and V for all heads must be cached during decoding.

**MQA** sets `n_kv_heads = 1`. There is one `K, V` (still `d_k`-wide) shared by all query heads.
The Q-projection is unchanged; you just reuse the same K/V in every head's `softmax(Q_h Kᵀ)V`.

**GQA** sets `n_kv_heads = G` for some `1 ≤ G ≤ n_heads`. The `n_heads` query heads are split
into `G` groups; all heads in a group share one K/V. `G = n_heads` recovers MHA; `G = 1` recovers
MQA.

**Memory savings.** KV-cache size during decoding is:

```
MHA:  T · d_kv · n_heads
MQA:  T · d_kv · 1          (n_heads× smaller)
GQA:  T · d_kv · n_kv_heads (n_heads / n_kv_heads × smaller)
```

For a typical Llama-3 setup (`n_heads=32, n_kv_heads=8, d_kv=128, T=128k`), GQA cuts the cache
4× vs MHA — from ~16 GB/layer to ~4 GB/layer. That's the difference between "doesn't fit" and
"fits."

**Why it works (quality-wise).** Post-hoc analysis of MHA models shows many K/V heads are highly
redundant — they attend to similar things. Sharing them across groups loses little because there
was little unique information in the duplicates to begin with. This is the same empirical
observation, at the head level, that motivates DeepSeek's MLA (3.1) at the *dimension* level.

**Uptraining (the GQA trick).** Take an MHA checkpoint. For each group of `n_heads/G` K/V heads,
average them into one. The model is now GQA but slightly degraded. Continue pretraining for ~5%
of the original token budget; quality recovers to ≈ MHA. This is how the ecosystem converted
existing MHA models to GQA without retraining from scratch.

### Part 2 — FlashAttention: tiling + online softmax

The naive algorithm:

```
S = Q @ K.T            # T×T, written to HBM
P = softmax(S, mask)   # T×T, read S from HBM, write P to HBM
O = P @ V              # read P from HBM
```

Three HBM round-trips of a `T×T` matrix. At `T=128k`, `d=128`, `S` is ~16 GB per head — you
cannot even fit it, and the read/write traffic dominates wall-clock.

**FlashAttention's two ideas:**

1. **Tiling.** Load Q, K, V in blocks small enough to fit in SRAM (the GPU's on-chip cache, ~20
   MB vs 80 GB HBM). Compute partial scores `S_block = Q_block @ K_blockᵀ` *in SRAM*.

2. **Online softmax** (the key trick). Softmax needs a row-wise max for numerical stability, but
   in tiled form you only see part of the row at a time. The online softmax algorithm maintains a
   *running max* `m` and *running sum* `ℓ` per row, and *rescales* the accumulated output when a
   new block pushes the max higher:

   ```
   for each K_block, V_block:
       S_block = Q_block @ K_blockᵀ              # SRAM
       m_new   = max(m_old, rowmax(S_block))
       O       = O * exp(m_old - m_new)          # rescale old accumulator
       P_block = exp(S_block - m_new)            # SRAM
       O       = O + P_block @ V_block           # SRAM
       ℓ       = exp(m_old - m_new)*ℓ + rowsum(P_block)
       m       = m_new
   O = O / ℓ                                     # final normalize, write to HBM
   ```

   The full `T×T` matrix **never exists in HBM** — only block-sized chunks live in SRAM. The final
   output `O` is bit-identical (up to FP rounding) to the naive computation.

**Why this is fast.** GPUs have ~10× more FLOPs than memory bandwidth. Naive attention was
bandwidth-bound (spending most time moving `T×T` around). FlashAttention is FLOP-bound (spending
time computing in SRAM), which is what the hardware is good at. HBM traffic drops from
`O(T²·d)` to `O(T·d²)`, a large constant-factor win.

**FlashAttention-2 (2023):** Same algorithm, better *work partitioning* — fewer warp-level idle
cycles, better occupancy on A100/H100. ~2× over FA-1.

**FlashAttention-3 (2024, H100):** Uses FP8 (lower precision, 2× throughput) and *async*
pipelining (overlap the softmax matmul with the `PV` matmul using the H100's async copy units).
Another ~2× on H100.

## Architecture diff

| Attention variant | KV-cache memory | Quality | Adoption |
|---|---|---|---|
| MHA (full) | 1.0× | best | legacy (GPT-2/3, BERT) |
| MQA | 1/n_heads × | small loss | PaLM, Falcon, StarCoder |
| **GQA** | n_kv/n_heads × | ≈ MHA | **Llama-2/3, Mistral, Qwen2, Gemma, …** |
| (kernel) naive | — | — | don't use |
| (kernel) **FlashAttention-2/3** | — | exact | **universal** |

Note GQA and FlashAttention are **orthogonal** — GQA changes the *math* (how many KV heads),
FlashAttention changes the *kernel* (how the math is computed). A modern model uses GQA *and*
runs it through FlashAttention. They compose.

## Why it mattered / legacy

- **GQA + FlashAttention is the baseline.** Every Phase-3 model uses this combination. When a
  model card says "GQA, n_kv_heads=8, FlashAttention-2," that's this module.
- **Long context became possible.** Pre-FlashAttention, 8k context was painful; post, 128k is
  routine. The 1M-context claims of 2024–2025 (Qwen, MiniMax, GLM-4.5) rest on this foundation
  plus RoPE/YaRN (2.3) plus, for the most aggressive cases, MLA (3.1).
- **The "exact but IO-aware" philosophy.** FlashAttention's bigger intellectual contribution is
  the demonstration that you can get *large* speedups without *any* approximation, just by
  respecting the memory hierarchy. This inspired a wave of "fused kernel" work (FlashDecoding,
  FlashAttention-3, fused RMSNorm, fused RoPE, …) that is now standard practice.
- **The redundancy observation generalizes.** MQA/GQA work because K/V heads are redundant. MLA
  (3.1, DeepSeek-V2) takes this further: K/V *dimensions* are redundant too, so compress them
  with a low-rank projection. The through-line from MHA → MQA → GQA → MLA is "the KV cache is
  over-parameterized; find the redundancy and exploit it."

## Reproduction notes

- GQA's quality-matches-MHA result reproduces across Llama-scale ablations; the uptraining
  protocol (avg K/V heads, continue pretrain ~5%) is the standard recipe and works reliably.
- FlashAttention's speedups reproduce on A100/H100; the *exactness* is verifiable (compare outputs
  to naive attention, they match to FP rounding). FA-2/3 numbers are hardware-specific.
- MQA's "small quality loss" is task-dependent and larger than GQA's — this is why GQA displaced
  it despite MQA being earlier.

## Figures

- [`attention-efficiency.svg`](../../assets/svg/attention-efficiency.svg) — MHA/MQA/GQA head
  sharing + the FlashAttention tiling diagram.

## Related in this repo

- The attention being optimized: [Attention Is All You Need (1.1)](../../01-foundations/01-attention-is-all-you-need/).
- The KV-cache concept: [Transformer anatomy (1.0)](../../01-foundations/02-transformer-anatomy/).
- Where this all leads — the next step in KV compression: [DeepSeek MLA (3.1)](../../03-lab-architectures/02-deepseek/).
