# Activation Functions — GLU Variants Improve Transformer (SwiGLU)

> **Module 2.2 ⭐** · A single short paper by Noam Shazeer that quietly became the universal FFN
> default. Every flagship LLM since PaLM (2022) uses **SwiGLU**.

**Paper:** Shazeer — *GLU Variants Improve Transformer*, 2020.
**ArXiv:** [2002.05202](https://arxiv.org/abs/2002.05202)
**Local:** [`papers/shazeer2020-glu-variants-improve-transformer.pdf`](./papers/shazeer2020-glu-variants-improve-transformer.pdf)

![diagram](../../assets/svg/activations.svg)

---

## TL;DR

The classic Transformer FFN is `FFN(x) = max(0, x·W_up)·W_down` — a fixed nonlinearity (ReLU)
sandwiched between two matmuls. Shazeer's idea: replace the fixed nonlinearity with a **learned,
data-dependent gate** — `FFN(x) = (act(x·W_up) ⊙ x·W_gate)·W_down`, where `⊙` is element-wise
product and `W_gate` is a third learned matrix. This is the **Gated Linear Unit (GLU)** family,
and the variant with `silu` (a.k.a. Swish) as the activation — **SwiGLU** — is the one that won.
At matched FLOPs, it improves loss by ~0.3–0.5% over ReLU/GeLU FFNs, which is a lot for a
one-line change.

## The problem before

The FFN is where most of a Transformer's parameters live (it's the `4·d_model`-wide MLP), so its
design has outsized impact. By 2020 the activations in use were:

- **ReLU** (original Transformer, 1.1): `max(0, x)`. Hard zeroing → ~50% of units can be "dead"
  (never activate), wasting capacity.
- **GeLU** (GPT-2, BERT-large): `x·Φ(x)`, a smooth ReLU. Better gradients, no dead units, but
  still a *fixed* function applied element-wise.

The question: is there a better use of the same FLOPs?

## What it accomplished

Shazeer ran a clean ablation: same Transformer, same FLOPs, only the FFN activation varies. The
GLU family (especially SwiGLU and GeGLU) beat ReLU and GeLU baselines on every configuration
tested. The improvement is small in loss terms (~0.3–0.5%) but **free** at inference (same
architecture family) and **reproduces everywhere** — which is why it became universal.

## How it works

### Gated Linear Units (the general form)

$$\text{GLU}(x) = (xW_1 \odot \sigma(xW_2)), \quad \sigma = \text{some activation}$$

The output is the **element-wise product** of two linear projections of `x`. One projection is
the "value" path; the other, passed through `σ`, is the "gate" that decides per-feature whether
the value passes through. The gate is **data-dependent** (it depends on `x`), unlike ReLU/GeLU
whose gate is a fixed function of the pre-activation.

### The variants Shazeer tested

| Name | Formula | Notes |
|---|---|---|
| ReGLU | `(xW_1) ⊙ ReLU(xW_2)` | GLU with ReLU gate |
| GeGLU | `(xW_1) ⊙ GeLU(xW_2)` | GLU with GeLU gate |
| **SwiGLU** | `(xW_1) ⊙ Swish(xW_2)` = `(xW_1) ⊙ (silu(xW_2))` | **the winner** |

where `silu(x) = x·σ(x)` (sigmoid linear unit, a.k.a. Swish).

### The FLOPs-parity trick (important and easy to get wrong)

A naive GLU FFN has **three** matmuls (`W_up, W_gate, W_down`) vs. the classic FFN's **two**, so
it's 50% more FLOPs at the same `d_ff`. To make the comparison fair, Shazeer **scales `d_ff` down
by a factor of 2/3**, so the parameter count and FLOPs match the baseline. The standard
convention that emerged:

```
classic:  d_ff = 4 · d_model                          (2 matmuls)
SwiGLU:   d_ff = (2/3) · 4 · d_model  ≈  2.67 · d_model   (3 matmuls, ~same FLOPs)
```

This is why you'll see `d_ff ≈ 2.67·d_model` (or rounded) in every SwiGLU model config — it is
the FLOPs-matched equivalent of the classic `4·d_model`.

### Why the gate helps

A fixed activation like ReLU applies the *same* threshold (zero) to every feature on every input.
A learned gate `x·W_gate` can produce a *different* gating pattern per input — for "code" tokens
it might gate up the syntax features, for "French" tokens the language features, etc. This is a
small per-token routing decision, conceptually a tiny cousin of Mixture-of-Experts (2.5) — and the
empirical win is consistent with "more data-dependent routing = better."

## Architecture diff

| FFN variant | Matmuls | d_ff (FLOP-matched) | Used in |
|---|---|---|---|
| ReLU | 2 | 4·d | Transformer 2017, BERT, GPT-1/2 |
| GeLU | 2 | 4·d | GPT-2/3, BERT-large |
| **SwiGLU** | 3 | **(2/3)·4·d ≈ 2.67·d** | **Llama, Qwen, DeepSeek, GLM, MiniMax, PaLM, Gemma, Mistral** |

## Why it mattered / legacy

- **Universal adoption.** Find a 2022+ flagship LLM that *doesn't* use SwiGLU — it's a short
  list. The cost (one extra matmul) is trivial; the benefit (consistent loss improvement)
  reproduces across labs. This is the cleanest "free win" in modern LLM architecture.
- **The "data-dependent gating" idea generalizes.** SwiGLU's gate is a per-token, per-feature
  routing decision. The same philosophy — *let the data decide which path to activate* — shows up
  at a larger scale in MoE routing (2.5) and at attention scale in DeepSeek's MLA (3.1). Once you
  see SwiGLU as "the smallest possible learned gate," the rest of the 2022–2024 architecture
  literature reads more coherently.
- **silu became the default activation generally.** Even outside FFNs (e.g. some attention
  gating, some SSM blocks like Mamba's selective gate, 2.6), `silu` is now the go-to smooth
  nonlinearity.

## Reproduction notes

The ablation is small and clean — reproduces trivially. The ~0.3–0.5% loss improvement is modest
but **extremely consistent**, which is the only reason it became universal: any single lab might
have written it off as noise, but every lab that tried it saw the same direction.

## Figures

- [`activations.svg`](../../assets/svg/activations.svg) — ReLU vs GeLU vs SwiGLU FFN structures
  side-by-side with the FLOPs-parity note.

## Related in this repo

- The block this sits inside: [Transformer anatomy (1.0)](../../01-foundations/02-transformer-anatomy/).
- The bigger-scale version of "learned gating": [Mixture of Experts (2.5)](../05-mixture-of-experts/).
- Where Shazeer's name shows up again: [MQA (2.4)](../03-attention-efficiency/), [Sparse MoE (2.5)](../05-mixture-of-experts/) — he wrote three of the most-cited "swap-in" papers single-handedly.
