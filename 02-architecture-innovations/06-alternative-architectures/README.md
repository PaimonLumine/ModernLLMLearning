# Alternative Architectures — Mamba / Selective State-Space Models

> **Module 2.6** · The first serious challenge to attention since 2017. Mamba (2023) showed a
> recurrent, **input-dependent** state-space model can match Transformers on language at
> `O(T)` compute. By 2024 the verdict settled: pure SSMs lose on retrieval, but
> **SSM-attention hybrids** are competitive and ship in MiniMax-01, Nemotron-H, GLM-4.5, Jamba.

**Paper:** Gu & Dao — *Mamba: Linear-Time Sequence Modeling with Selective State Spaces*, 2023.
**ArXiv:** [2312.00752](https://arxiv.org/abs/2312.00752)
**Local:** [`papers/gu2023-mamba-linear-time-sequence-modeling-with-selective-state-spaces.pdf`](./papers/gu2023-mamba-linear-time-sequence-modeling-with-selective-state-spaces.pdf)

![diagram](../../assets/svg/mamba-ssm.svg)

---

## TL;DR

A **state-space model (SSM)** is a recurrence: `h_t = A·h_{t-1} + B·x_t`, output `y_t = C·h_t`. The
whole history is compressed into the fixed-size state `h_t`, so compute is `O(T·N)` (not
`O(T²)`) and decode memory is `O(N)` (not `O(T)` like the KV cache). Classical SSMs (S4, 2021)
fixed `A, B, C` as learned-but-input-independent parameters — they were great at long-range
*signal modeling* (audio, ECG) but couldn't compete with attention on language.

**Mamba's contribution**: make `A, B` **input-dependent** (selective). The model now *decides per
token* whether to write a lot into the state (selective forgetting/remembering), exactly as
attention's softmax decides per token where to look. This closes the quality gap on language
while keeping `O(T)` compute. The 2024+ lesson: pure Mamba still loses on tasks needing *exact*
in-context retrieval (where attention's dense lookup wins), so production models **hybridize** —
mostly SSM layers with an attention layer every `k`-th position.

## The problem before

Attention (1.1) has two costs that grow with sequence length `T`:

1. **Compute**: `O(T²·d)` for the `T×T` attention matrix.
2. **Decode memory**: `O(T)` for the KV cache (1.0, 2.4).

For `T < 8k` and FlashAttention (2.4) these are fine. But as context ambitions grew to 100k–1M,
the quadratic compute and linear cache became the wall. RNNs have `O(T)` compute and `O(1)`
decode memory — *if* you could make them as good as attention. Pre-Mamba SSMs (S4, S5, H3)
couldn't: their dynamics were input-independent, so they couldn't do the "look at this specific
earlier token" behavior that attention excels at.

## What it accomplished

- **Mamba-3B** matched a 3B Transformer on language modeling perplexity and several zero-shot
  benchmarks, at `O(T)` compute and `O(1)` decode memory.
- Showed **selectivity** is the missing ingredient: input-dependent dynamics are what let an SSM
  compete with attention on language, where fixed-dynamics SSMs (S4) could not.
- Established a **hardware-efficient parallel scan** algorithm so Mamba trains as fast as
  FlashAttention-equivalent Transformers on GPUs (the recurrence is parallelized via prefix-scan,
  not unrolled sequentially).
- Spawned the hybrid wave: **Jamba** (1 SSM : 7 attention), **MiniMax-01** (3.5),
  **Nemotron-H** (3.4), **GLM-4.5** (3.6), **Zamba** — all interleave Mamba-style SSM layers with
  (sparse) attention.

## How it works

### The classical SSM (continuous → discrete)

A continuous-time state-space model:

$$h'(t) = A\,h(t) + B\,x(t), \quad y(t) = C\,h(t)$$

Discretize with step `Δ` (zero-order hold): `Ā = exp(ΔA)`, `B̄ = (ΔA)^{-1}(exp(ΔA) - I)·ΔB`, giving
the discrete recurrence:

$$h_t = \bar{A}\,h_{t-1} + \bar{B}\,x_t, \quad y_t = C\,h_t$$

S4 (2021) learned `A, B, C, Δ` as parameters — but they were **the same for every input token**.
This is the problem: a fixed `A` can't decide "forget everything" for a comma and "remember
hard" for a key fact.

### Mamba's selectivity

Mamba makes `B, C, Δ` (and via `Δ`, `Ā, B̄`) **functions of the input** `x_t`:

```
Δ_t = softplus(x_t · W_Δ)            ← step size, input-dependent
B_t = x_t · W_B                       ← input-dependent write projection
C_t = x_t · W_C                       ← input-dependent read projection
Ā_t = exp(Δ_t · A)                    ← state transition now depends on x_t
B̄_t = Δ_t · B_t                       (simplified discretization)
h_t = Ā_t · h_{t-1} + B̄_t · x_t
y_t = C_t · h_t
```

Now the model can:
- **Selectively forget** — if `Δ_t` is small, `Ā_t ≈ I` and the state barely changes (ignore this
  token).
- **Selectively write** — if `Δ_t` is large, `Ā_t ≈ 0` and the state is *replaced* by `B̄_t·x_t`
  (reset to this token's content).
- **Selectively read** — `C_t` decides *what part of the state* to read out as the output.

This is structurally analogous to attention's softmax: attention decides *where to look*
(input-dependent); Mamba decides *what to remember* (input-dependent). Different mechanism, same
"data-dependent routing" intuition (cf. SwiGLU 2.2, MoE 2.5).

### Hardware efficiency: the parallel scan

A naive recurrence is sequential — you can't compute `h_t` until `h_{t-1}`. Mamba uses a
**prefix-scan** algorithm (an associative, parallelizable reduction) to compute all `h_t` in
`O(log T)` sequential steps on GPU. Combined with kernel fusion (compute `Δ, B, C, A, h, y` in
one SRAM-resident kernel, FlashAttention-style), Mamba's training throughput matches or beats
Transformer + FlashAttention at the same parameter count, and is much faster at long `T`.

### Why pure Mamba still loses on retrieval

Attention's `T×T` matrix is a *lossless, addressable* lookup: token `t` can directly copy any
specific earlier token. Mamba's `h_t` is a *compressed, fixed-size* summary: if the relevant
token was overwritten by later tokens (because `Δ` was large), it's gone. On tasks like
"needle-in-haystack" retrieval or in-context learning with many examples, attention's exact
lookup wins.

This is why **hybrids** dominate: use SSM layers (cheap, long-range, compressed) for the bulk of
the model, and drop in an attention layer every `k`-th position (e.g. 1-in-8) to provide the
exact-recall path. The attention layers are the "memory registers"; the SSM layers are the
"working memory."

## Architecture diff

| Aspect | Transformer (attention) | Classical SSM (S4) | **Mamba (selective SSM)** | Hybrid (e.g. Jamba) |
|---|---|---|---|---|
| Compute | `O(T²·d)` | `O(T·d·N)` | `O(T·d·N)` | mixed |
| Decode memory | `O(T)` KV cache | `O(N)` fixed | `O(N)` fixed | mostly `O(N)`, attention layers `O(T)` |
| Dynamics | input-dependent (softmax) | **fixed** | **input-dependent (selective)** | mixed |
| Exact in-context recall | strong | weak | weak | strong (via attn layers) |
| Long-context wall | quadratic | none | none | none (mostly) |

## Why it mattered / legacy

- **Selectivity is the conceptual breakthrough.** The reason S4 couldn't beat attention is that
  its dynamics were input-independent; Mamba's `Δ_t(x_t)` fixes exactly that. This generalizes:
  any fixed-dynamics sequence model is likely to lose to a data-dependent one — a principle that
  shows up across modern architecture design.
- **Hybrids are the practical legacy.** Pure Mamba is a research result; **MiniMax-01 (3.5),
  Nemotron-H (3.4), GLM-4.5 (3.6)** are products. They ship Mamba-style SSM layers interleaved
  with attention, getting most of the `O(T)` efficiency with attention's retrieval capability.
  When a 2025 model card says "linear attention hybrid" or "SSM-Transformer hybrid," this is
  the family.
- **Linear-attention as the middle ground.** MiniMax-01's "Lightning Attention" (3.5) is a
  *linearized* attention (kernelized so the `T×T` matrix never forms) rather than an SSM, but the
  goal is identical: `O(T)` compute, fixed-size state. The two approaches (selective SSM,
  linearized attention) are converging on the same niche.

## Reproduction / verification notes

- Mamba-3B's perplexity match to a 3B Transformer reproduces in open re-implementations
  (the official `mamba` repo and `mamba2`).
- The "pure SSM underperforms on retrieval" finding reproduces cleanly on needle-in-haystack and
  in-context-learning benchmarks — this is now well-established and is the empirical reason
  everyone hybridizes.
- Hybrid recipes are still maturing; the exact SSM:attention ratio and where to place attention
  layers are active research, not settled. Treat specific hybrid model numbers as "lab recipe"
  rather than "fundamental truth."

## Figures

- [`mamba-ssm.svg`](../../assets/svg/mamba-ssm.svg) — Transformer attention vs Mamba's
  selective recurrence, with the hybrid verdict.

## Related in this repo

- The attention Mamba challenges: [Attention (1.1)](../../01-foundations/01-attention-is-all-you-need/),
  [FlashAttention (2.4)](../03-attention-efficiency/).
- Where Mamba landed in production: [MiniMax-01 (3.5)](../../03-lab-architectures/05-minimax/),
  [Nemotron-H (3.4)](../../03-lab-architectures/03-nvidia/), [GLM-4.5 (3.6)](../../03-lab-architectures/06-glm/).
