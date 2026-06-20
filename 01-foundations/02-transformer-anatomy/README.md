# Transformer Anatomy — The Reference Block

> **Module 1.0** · No single paper — this is *our* assembly of the vocabulary every later module
> assumes. Read this once, then come back whenever a later module says "the usual Transformer block".

---

## TL;DR

A modern LLM is a stack of **identical residual blocks**. Each block does two things to the
hidden state `x ∈ ℝ^{B×T×d_model}`:

1. **Mix information across positions** — *self-attention*.
2. **Mix information across channels** (within each position) — *feed-forward network*.

Each sublayer is wrapped by a residual connection and a normalization. The exact placement of the
normalization (pre- vs. post-LN) and the choice of normalizer / activation / attention variant is
what the rest of Phase 2 is about. Here we nail down the *skeleton*.

![decoder-only block](../../assets/svg/transformer-block-anatomy.svg)

---

## The residual stream as the spine

The single most useful mental model (popularized by Anthropic's *A Mathematical Framework*) is:

> The **residual stream** is a sequence of vectors `x_1, …, x_T`, one per token position. Every
> sublayer (attention, FFN, later: MoE, MTP head) is a **read → compute → write** operation that
> adds its output back into the stream.

Concretely, for layer `ℓ`:

```
x^ℓ  →  Attention  →  +x^ℓ  =  x^{ℓ, mid}
x^{ℓ, mid}  →  FFN  →  +x^{ℓ, mid}  =  x^{ℓ+1}
```

This is why you can stack 100+ layers without the gradient blowing up — information needed late can
flow straight down the residual stream from the embedding, bypassing every transformation. It is
also why **attention and FFN are the only two "real" compute ops**: everything else is routing,
normalizing, or saving.

## Sublayer 1 — Multi-Head Self-Attention (MHA)

Given `x ∈ ℝ^{T×d_model}`, project into queries, keys, values:

```
Q = x W_Q ∈ ℝ^{T×d_model}      (split into n_heads heads of dimension d_k = d_model / n_heads)
K = x W_K ∈ ℝ^{T×d_model}      (same)
V = x W_V ∈ ℝ^{T×d_model}      (same)
```

For each head `h`, compute:

```
head_h = softmax( Q_h K_hᵀ / √d_k + M ) · V_h
```

where `M` is the causal mask (`M_ij = 0 if j ≤ i else -∞`). Concatenate heads and project:

```
MHA(x) = concat(head_1, …, head_{n_heads}) · W_O
```

**Why √d_k?** The dot product of two random vectors of dimension `d_k` has variance ~`d_k`.
Without scaling, larger `d_k` pushes softmax into saturated regions where gradients vanish.
Scaling by `1/√d_k` keeps the argument at unit variance regardless of head width.

**Why multiple heads?** A single attention is a weighted average — it can only mix along one
"direction" of similarity at a time. Multiple heads let the model attend by *different* similarity
criteria in parallel (syntax, coreference, position, …) and combine them. This is the empirical
justification; it is *not* rigorously necessary, and indeed GQA/MQA (module 2.4) reduce the head
count on the K/V side specifically because many heads end up redundant.

### The KV cache (the thing every efficiency paper targets)

During **training** the whole sequence is known, so `Q, K, V` are all `T`-long and computed once.

During **autoregressive decoding**, at step `t` the model needs `Q_t` (new) but also `K_{1:t}`,
`V_{1:t}` (old). Recomputing the old ones every step is `O(T²)` total; **caching** them turns each
step into `O(T)` compute but `O(T · d_kv · n_kv_heads)` **memory**. The cache is the dominant
memory cost at long context — which is exactly what **MQA / GQA (2.4)** and **MLA (3.1, DeepSeek)**
attack.

## Sublayer 2 — The Feed-Forward Network (FFN)

The FFN is applied **per-position** (no mixing across `T`):

```
classic:   FFN(x) = max(0, x W_up) W_down        # 2 matmuls, ReLU, d_model → d_ff → d_model
modern:    FFN(x) = ( silu(x W_up) ⊙ x W_gate ) W_down   # SwiGLU, 3 matmuls (see 2.4)
```

with `d_ff ≈ 4·d_model` (classic) or `≈ (8/3)·d_model` (SwiGLU, to keep FLOPs parity). The FFN is
where the model stores **knowledge**: a classic result is that FFN neurons correspond to
interpretable features (e.g. "French", "code", "折射). It is also where most of the parameters
live, which is why **Mixture-of-Experts (2.5)** multiplicatively expands *this* sublayer rather
than attention.

## Normalization: pre-LN vs. post-LN

The original Transformer used **post-LN**: `LayerNorm(x + Sublayer(x))`. This trains unstably at
depth because gradients through the residual path are modulated by the LN's variance, leading to
exploding/vanishing signals early in training.

**Pre-LN** (Xiong et al. 2020, module 2.1): `x + Sublayer(LayerNorm(x))`. The residual path is now
a clean identity, so gradients flow straight through. This is what **every modern LLM uses**.
Module 2.1 covers the further swap to **RMSNorm** (drop the mean-subtraction, keep the scaling),
which removes one statistic and is slightly faster at no quality cost.

## The vocabulary head & loss

After `n_layers` blocks, the final hidden state `x^{L} ∈ ℝ^{T×d_model}` is projected to vocabulary
logits by `W_unembed ∈ ℝ^{d_model × V}` (often tied to the input embedding matrix) and a softmax +
cross-entropy against the **next token** is the pretraining loss:

```
L = -Σ_t  log p(x_{t+1} | x_{≤t})
```

That is the entire training objective of a base LLM. Everything in Phase 4 is about *what* you put
in `x` and *how* you weight the loss.

## The three "shapes" of Transformer

| Shape | Stack | Example | Descendant still in use? |
|---|---|---|---|
| **Encoder-only** | n × encoder block; bidirectional; MLM | BERT | Embedding models, rerankers (incl. NV-Embed, 3.3) |
| **Decoder-only** | n × decoder block; causal; next-token | GPT, Llama, Qwen, DeepSeek, GLM… | **Yes — this is ~all modern LLMs** |
| **Encoder–decoder** | encoder + cross-attention + decoder | T5, original Transformer | Mostly abandoned for LLMs; survives in translation / some MoE designs |

The rest of this curriculum almost exclusively discusses the **decoder-only** shape, because that
is what every lab in Phase 3 builds. The reason is empirical, not theoretical: by 2020 it became
clear that the simplicity of "predict the next token" + scale + the residual stream's flexibility
dominated the alternatives.

---

## Architecture diff table (this module = "the default")

| Component | Default (this module) | What Phase 2 swaps in |
|---|---|---|
| Position info | none defined here (depends on PE) | RoPE / ALiBi / NoPE (2.3) |
| Normalizer | LayerNorm, pre-LN | RMSNorm (2.1) |
| Attention | full MHA, `n_kv_heads = n_heads` | MQA / GQA (2.4), FlashAttention kernel (2.4), MLA (3.1) |
| FFN | ReLU, `d_ff = 4·d_model` | SwiGLU (2.2); MoE (2.5) |
| Causal mask | full lower-triangular | sliding window + global (3.5) |
| Head | linear `W_unembed`, next-token CE | + MTP head (3.1, 3.6) |

---

## Figures

- [`transformer-block-anatomy.svg`](../../assets/svg/transformer-block-anatomy.svg) — the diagram
  above. Open in a browser.

## What to remember

- **Two compute ops**: attention (across positions) and FFN (across channels).
- **One spine**: the residual stream. Pre-LN keeps it clean.
- **Two costs at decode time**: FLOPs (small, per new token) and **KV-cache memory** (grows with
  context). The second is the lever the entire 2024–2025 efficiency wave pulls on.

Next: the paper that defined all of the above → [Attention Is All You Need](../01-attention-is-all-you-need/).
