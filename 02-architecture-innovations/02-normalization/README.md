# Normalization — LayerNorm, Pre-LN, RMSNorm, DeepNorm

> **Module 2.1 ⭐** · Four papers, one question: *where do you put the normalizer, and what
> statistic does it use?* The answer determines whether your model trains at depth.

**Papers (all local in `./papers/`):**
- Ba, Kiros, Hinton — *Layer Normalization*, 2016. ArXiv [1607.06450](https://arxiv.org/abs/1607.06450)
- Zhang & Sennrich — *Root Mean Square Layer Normalization*, NeurIPS 2019. ArXiv [1910.07467](https://arxiv.org/abs/1910.07467)
- Xiong et al. — *On Layer Normalization in the Transformer Architecture*, ICML 2020. ArXiv [2002.04745](https://arxiv.org/abs/2002.04745)
- Wang et al. — *DeepNet: Scaling Transformers to 1,000 Layers*, ICLR 2022. ArXiv [2203.00555](https://arxiv.org/abs/2203.00555)

![diagram](../../assets/svg/normalization.svg)

---

## TL;DR

The original Transformer normalized **after** the residual add (post-LN). This trains fine at
6–12 layers but blows up beyond ~30 because gradients flowing down the residual path get
modulated by the LayerNorm's variance term. **Pre-LN** (move the norm *before* the sublayer)
restores a clean identity residual path and is stable at any depth — this is what every modern
LLM uses. **RMSNorm** then drops the mean-subtraction from LayerNorm (keep only the RMS scaling),
which is ~7–9% faster with no measurable quality loss — also universally adopted. **DeepNorm** is
a clever post-LN variant that, via a single scalar `α` on the residual and a matched init scheme,
makes post-LN stable at 1000+ layers; it's specialized and rare in flagships.

## The problem before

Batch normalization (Ioffe & Szegedy 2015) had revolutionized CNNs but is awkward for
sequence models: the "batch" statistic is meaningless when sequences have variable length and
attention mixes positions. **Layer Normalization** (Ba 2016) was the adaptation — normalize over
the *feature* dimension of each token independently, no batch dependence. The original
Transformer adopted it in **post-LN** position (`LayerNorm(x + Sublayer(x))`) and that was the
default until ~2019.

Then people tried to stack Transformers deeper (for capacity) and training diverged. Xiong et al.
(2020) pinned the cause on the post-LN placement.

## What it accomplished (each paper)

### LayerNorm (Ba 2016)
- Defined the operation that all of the below modify. Made normalization practical for RNNs and
  Transformers by being batch-independent and per-token.

### Pre-LN (Xiong et al. 2020)
- Proved theoretically and empirically that **pre-LN** (`x + Sublayer(LN(x))`) has a cleaner
  gradient flow: the residual path is a pure identity, so gradients to early layers aren't
  attenuated by LN's variance. Showed pre-LN enables training *without* learning-rate warmup,
  at greater depth.
- This single architectural change is arguably the most important "invisible" enabler of modern
  deep LLMs (32–120 layers).

### RMSNorm (Zhang & Sennrich 2019)
- Observed that the **mean-subtraction** in LayerNorm is empirically unnecessary — the re-scaling
  is what does the work. RMSNorm keeps only the RMS (root mean square) denominator.
- ~7–9% faster than LayerNorm, identical or marginally better downstream. Adopted by Llama,
  Qwen, DeepSeek, GLM, … — i.e. essentially **every 2022+ LLM**.

### DeepNorm (Wang et al. 2022)
- For *extreme* depth (they train 1000-layer Transformers), pre-LN's "weak final representation"
  problem matters: because every sublayer sees a normalized (unit-variance) input, the residual
  stream doesn't grow in magnitude with depth, capping expressivity.
- DeepNorm keeps **post-LN** but multiplies the residual by a constant `α > 1` and downscales the
  sublayer init by `β` so that `α·x + Sub(x) ≈ x` at init — the residual dominates, stability is
  preserved, but post-LN's stronger gradient signal is retained. Trained 1000-layer models
  stably, setting depth records.

## How it works — the math

### LayerNorm

$$\text{LN}(x) = \gamma \odot \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} + b, \quad
  \mu = \frac{1}{d}\sum_i x_i,\ \ \sigma^2 = \frac{1}{d}\sum_i (x_i - \mu)^2$$

`μ, σ²` are computed **per token** over the feature dimension `d`. `γ, b` are learned per-feature.

### RMSNorm

$$\text{RMSNorm}(x) = \gamma \odot \frac{x}{\sqrt{\frac{1}{d}\sum_i x_i^2 + \epsilon}}$$

No mean, no bias. The justification (Zhang & Sennrich §3): in LayerNorm the re-scaling by
`1/√σ²` is the part that prevents magnitude explosion; the mean-centering is a side effect of
borrowing the BatchNorm formula and contributes little. Empirically: ablate the mean, lose
nothing, save a sum + subtract.

### Pre-LN vs post-LN — why placement matters

Write one sublayer wrap as:

```
post-LN:  y = LN(x + Sub(x))
pre-LN:   y = x + Sub(LN(x))
```

Backprop through the residual in **post-LN** gives `∂y/∂x = LN'(·)·(I + Sub'(x))` — the
`LN'` factor is data-dependent and can be small, so gradients to early layers are modulated by
every downstream LN. In **pre-LN** the residual term is `∂y/∂x = I + Sub'(LN(x))·LN'(x)`, so
the identity `I` flows straight through unattenuated. At depth, this is the difference between
"trains" and "diverges."

The cost of pre-LN: because every sublayer input is normalized to unit variance, the residual
stream's magnitude doesn't grow with depth, which can cap expressivity. This is exactly what
DeepNorm fixes for the extreme-depth regime.

### DeepNorm

$$y = \text{LN}\big(\alpha \cdot x + \text{Sub}(x)\big), \quad W_{\text{Sub}} \sim \mathcal{N}(0, \beta^2)$$

Pick `(α, β)` so that at initialization `α·x + Sub(x) ≈ x` — the residual dominates and the
post-LN gradient is well-behaved. Concretely `α` is `O(depth)`-ish for the attention path and
different for FFN. The init scaling `β` keeps `Sub(x)` small initially. Result: post-LN's
training signal + pre-LN-like stability.

## Architecture diff (the whole module in one table)

| Variant | Position | Statistic used | Stable depth | Used in 2025 LLMs? |
|---|---|---|---|---|
| Post-LN (original) | after add | μ, σ² | ~12 | only in legacy models |
| **Pre-LN** | before sublayer | μ, σ² | 100+ | **yes (with RMSNorm below)** |
| **RMSNorm** | (usually pre-LN) | σ² only (no μ) | 100+ | **yes — universal** |
| DeepNorm | after add | μ, σ² + α,β init | 1000+ | rare; extreme-depth experiments |

## Why it mattered / legacy

- **Pre-LN + RMSNorm is the invisible default.** Every model in Phase 3 uses it. When a model
  card says "we use RMSNorm" with no further comment, it means pre-LN + RMSNorm.
- The deeper lesson — **"keep the residual path clean"** — recurs throughout modern LLM design.
  It's the same principle that motivates the residual stream mental model (1.0), and the same
  reason MTP heads (3.1) and MoE routers (2.5) are designed to add to, not replace, the residual.
- DeepNorm's `(α, β)` trick is a precursor idea to a broader 2022–2024 theme: **fixing
  initialization and residual scaling** to stabilize extreme configurations (e.g. DeepSeek-V3's
  auxiliary-loss-free MoE balancing, 3.1, has the same flavor — make the new mechanism
  perturbative at init).

## Reproduction notes

- RMSNorm's "no quality loss vs LayerNorm" reproduces across Llama-scale ablations.
- Pre-LN's "stable without warmup" reproduces; in practice most modern training *still* uses
  warmup for other reasons (optimizer state, MoE routing stability), so "no warmup needed" is a
  theoretical claim more than a production one.
- DeepNorm's 1000-layer results reproduce but the recipe is finicky; few groups have reason to
  go that deep, since width + MoE (2.5) is usually more compute-efficient than extreme depth.

## Figures

- [`normalization.svg`](../../assets/svg/normalization.svg) — the four layouts side-by-side with
  the equation strip and the "what modern models use" verdict.

## Related in this repo

- Where the norm lives in the block: [Transformer anatomy (1.0)](../../01-foundations/02-transformer-anatomy/).
- The other "swap-in" default component: [SwiGLU activations (2.2)](../04-activation-functions/).
