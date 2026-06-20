# Scaling Laws — Kaplan (2020) and Chinchilla (2022)

> **Module 4.1 ⭐** · The empirical framework that tells you *how* to spend a fixed compute
> budget: how big a model, how much data, for how long. Kaplan founded the field; Chinchilla
> corrected it; the 2024+ "overtraining" turn reframed it from train-optimal to serve-optimal.

**Papers (local in `./papers/`):**
- Kaplan, McCandlish, Henighan, … — *Scaling Laws for Neural Language Models*, 2020.
  ArXiv [2001.08361](https://arxiv.org/abs/2001.08361)
- Hoffmann, Borgeaud, Mensch, … — *Training Compute-Optimal Large Language Models*
  (Chinchilla), 2022. ArXiv [2203.15556](https://arxiv.org/abs/2203.15556)

**Diagram:** [`chinchilla-scaling.svg`](../../assets/svg/chinchilla-scaling.svg)

---

## TL;DR

Training a Transformer incurs a compute cost `C ≈ 6·N·D` (FLOPs, where `N` = parameter count,
`D` = tokens trained). The central question of scaling laws: for fixed `C`, how should you split
it between `N` (bigger model) and `D` (more data)?

- **Kaplan (2020)**: loss is a smooth power law `L(N, D)`. Their reading: scale `N` faster than
  `D`. This motivated GPT-3 (175B params, only ~1.7 tokens/param).
- **Chinchilla (2022)**: re-ran with proper per-`(N,D)` learning-rate schedules and corrected
  FLOP accounting. Finding: **`N` and `D` should scale equally** — about **20 tokens per
  parameter** at the compute-optimal point. GPT-3 was heavily undertrained; Chinchilla 70B beats
  GPT-3 175B at less compute.
- **2024+ (the overtraining turn)**: Chinchilla optimizes *training* compute, but deployed models
  are *served* billions of times → inference dominates cost. So labs now **overtrain smaller
  models far past Chinchilla** (Llama-3-8B trained on ~1875 tokens/param!) to get cheaper
  inference at near-frontier quality. The law didn't break; the optimization target shifted.

## The problem before

Pre-2020, "how big should my model be / how much data" was answered by intuition and small
studies. Kaplan's contribution was to show loss is *predictable* as a function of `(N, D, C)` —
you could plan a training run from small-scale extrapolation. This is what made the
GPT-3→Chinchilla→Llama-3 progression rational rather than guesswork.

## What it accomplished

### Kaplan (2020)
- Established that test loss `L` decays as a power law in `N`, `D`, and `C` over many orders of
  magnitude, with no sign of saturation. This was the green light for "just scale."
- Provided a recipe (under their reading): for fixed compute, allocate more to `N` than `D`.
  Directly motivated GPT-3's 175B-parameter / ~300B-token config.

### Chinchilla (2022)
- Trained ~400 models from 70M to 16B parameters on 5B to 400B tokens, **with a learning-rate
  schedule tuned for each (N, D) target** (Kaplan used a single schedule, which biased the
  result).
- Found the compute-optimal allocation: `N* ∝ C^{0.5}`, `D* ∝ C^{0.5}` — i.e. **scale equally**,
  ~20 tokens/param.
- Trained **Chinchilla** (70B params, 1.4T tokens, ~20 tok/param) to validate: it beats GPT-3
  (175B, ~1.7 tok/param) on most benchmarks using less compute. The existence proof that GPT-3
  was undertrained and a smaller, well-trained model wins.

## How it works — the equations

### Kaplan's joint scaling law

$$L(N, D) = \left(\frac{N_c}{N}\right)^{\alpha_N} + \left(\frac{D_c}{D}\right)^{\alpha_D} + L_\infty$$

where `L_∞` is irreducible loss (entropy of natural text), `N_c, D_c` are constants, and the
exponents `α_N ≈ 0.076`, `α_D ≈ 0.095` (Kaplan's fit). Loss decomposes into a "parameter-limited"
term and a "data-limited" term.

The compute budget is `C = 6·N·D` (the 6 = 2 for forward + 4 for backward, per token per
parameter). Minimizing `L` subject to fixed `C` gives the optimal `N*(C), D*(C)` — Kaplan's fit
said `N*` grows faster than `D*`.

### Chinchilla's corrected law

$$L(N, D) = E + \frac{A}{N^\alpha} + \frac{B}{D^\beta}, \quad \alpha \approx 0.34,\ \beta \approx 0.28,\ \alpha/\beta \approx 1.22$$

Minimizing subject to `C = 6·N·D`:

$$N^*(C) \propto C^{0.5}, \quad D^*(C) \propto C^{0.5}, \quad \Rightarrow \quad D^*/N^* \approx 20$$

The difference from Kaplan comes from (a) the per-`(N,D)` LR schedule (Kaplan's single schedule
penalized the data-limited regime, making `D` look less valuable than it is), and (b) corrected
FLOP accounting. The methodological lesson — *match your LR schedule to your (N, D) target when
fitting a scaling law* — is as important as the numerical result.

### The 2024 overtraining turn

Chinchilla minimizes *training* compute for a target loss. But the total cost of a deployed model
is:

$$\text{TotalCost} \approx \underbrace{C_\text{train}}_{\text{once}} + \underbrace{N \cdot D_\text{serve}}_{\text{per-query, summed over billions of queries}}$$

When `D_serve` (total tokens generated across the model's life) is huge, the second term
dominates, and it's *proportional to `N`*. So you want **small `N`** for cheap serving, even at
the cost of more training. The strategy:

- Pick a smaller `N` than Chinchilla-optimal.
- Train it on *far* more than 20 tokens/param (overtrain) to recover the lost quality.
- Result: a small, cheap-to-serve model with near-frontier quality.

Examples (from open model cards):

| Model | Params | Training tokens | Tokens/param | vs Chinchilla |
|---|---|---|---|---|
| GPT-3 | 175B | ~300B | ~1.7 | undertrained (Kaplan-era) |
| Chinchilla | 70B | 1.4T | ~20 | compute-optimal |
| Llama-2-70B | 70B | 2T | ~29 | slightly over |
| Llama-3-70B | 70B | 15T | ~214 | ~10× overtrained |
| Llama-3-8B | 8B | 15T | ~1875 | ~90× overtrained |

The 8B number is the striking one: training a 8B model on 15T tokens is wildly past Chinchilla,
but the resulting model is cheap to serve and competitive with much larger compute-optimal
models. This is the 2024 default for "small efficient flagship" models.

### Compute-optimal vs. Chinchilla-vs-overtraining — the decision

| Regime | When to use | Why |
|---|---|---|
| Compute-optimal (Chinchilla) | One-off training, no serving, research | minimizes training cost for target loss |
| Overtrain small model | Deployed models with high query volume | serving cost dominates; small `N` wins |
| Undertrain big model (GPT-3-style) | never, in 2024+ | strictly dominated by Chinchilla |

## Why it mattered / legacy

- **Scaling laws made LLM training rational.** Every training-budget decision since 2020 invokes
  these curves. Without Kaplan, nobody would have bet on GPT-3's scale; without Chinchilla,
  nobody would have pivoted to data-heavy training.
- **The "20 tokens/param" rule of thumb** is the single most-cited training heuristic of the era,
  even after overtraining displaced it as the *target* (it remains the *lower bound* — you
  wouldn't train on *less* than 20/param in 2024+).
- **The methodology generalizes.** "Fit a smooth law on small runs, extrapolate to plan the big
  run" is now standard for compute, data mixing, context length, MoE sizing, etc. — not just
  `(N, D)`.
- **The overtraining turn reframed "optimal."** A recurring lesson: the optimization target
  matters as much as the law. Chinchilla is optimal for *training*; Llama-3 is "optimal" for
  *serving*. Both are correct under their objective.

## Reproduction / verification notes

- Both laws reproduce in open re-fits; the Chinchilla prescription (~20 tok/param) is robust
  across many studies. The exact exponents vary with the model family and data, but the
  *qualitative* findings (smooth power law; equal scaling; overtraining helps serving) are solid.
- The "emergent abilities scale with `N`" framing (often tied to scaling laws) was later
  complicated by Schaeffer et al. 2023 ([2310.13523](https://arxiv.org/abs/2310.13523)), who
  showed some "emergence" is an artifact of discontinuous metrics. Treat "capability emerges
  smoothly with scale" as approximate, not exact.
- Llama-3's token counts are from the open model card and verifiable indirectly (the released
  models match the claimed capability).

## Figures

- [`chinchilla-scaling.svg`](../../assets/svg/chinchilla-scaling.svg) — Kaplan vs Chinchilla vs
  the 2024 overtraining turn, with the tokens/param numbers.

## Related in this repo

- What Chinchilla tells you to do with the budget: [Pretraining (4.2)](../02-pretraining/).
- The architectural side of Google's contribution: [Google (3.2)](../../03-lab-architectures/01-google/).
- GPT-3, the undertrained baseline: [GPT family (1.3)](../../01-foundations/04-gpt-family/).
