# Reasoning — Chain-of-Thought and DeepSeek-R1

> **Module 4.4 ⭐** · How LLMs went from "can sometimes reason if you prompt them right" (CoT,
> 2022) to "are explicitly trained to reason via RL, then distilled into small models" (R1, 2025).
> This is the most consequential training-side development of 2024–2025, and it explains why
> on-policy RL (GRPO) returned after DPO (4.3) had seemingly made RL unnecessary.

**Papers (local in `./papers/`):**
- Wei, Wang, Narayan, Bonetta, Zhou, Wei — *Chain-of-Thought Prompting Elicits Reasoning in
  Large Language Models*, NeurIPS 2022. ArXiv [2201.11903](https://arxiv.org/abs/2201.11903)
- DeepSeek-AI — *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement
  Learning*, 2025. ArXiv [2501.12948](https://arxiv.org/abs/2501.12948)

**Diagram:** [`reasoning.svg`](../../assets/svg/reasoning.svg)

*(DeepSeek-R1's architecture is covered in 3.1; this module focuses on the reasoning-training
recipe. GRPO is introduced here because it's the reasoning-RL piece, not really an architecture
piece.)*

---

## TL;DR

Two phases:

1. **Chain-of-Thought (CoT) prompting (Wei 2022).** A *prompting* technique: include
   step-by-step reasoning in the few-shot examples (or just append "let's think step by step"),
   and the model follows the pattern, producing reasoning before the answer. Big gains on
   math/logic at scale. No training — pure in-context. Proved LLMs *can* reason, but only as well
   as the base model's latent capability allows.

2. **DeepSeek-R1 (2025).** A *training* recipe. Apply **GRPO** (Group Relative Policy
   Optimization) RL directly to a base model (DeepSeek-V3), with **verifiable rewards**
   (math/code correctness) — *no* supervised fine-tuning on human-written chains of thought.
   Reasoning behavior (long ` think ` traces, self-verification, backtracking) **emerges**. Then
   distill R1's outputs into small dense models, which punch far above their size. This reset the
   field's approach: reasoning is now a *training target*, not just a prompting trick.

## The problem before

Pre-2022, LLMs were bad at multi-step reasoning (arithmetic, logic, math word problems). They'd
jump straight to an answer and get it wrong. Wei et al.'s observation: humans solve such
problems *step by step*; maybe prompting the model to do the same would help. It did —
dramatically, but only above ~100B parameters (small models couldn't follow the CoT pattern).

But CoT is *prompting* — it elicits whatever reasoning capability the base model already has. To
make models *better* reasoners, you need to *train* them. The obstacle: where do you get
reasoning training data? Human-written chains of thought are expensive and the human's reasoning
may not match what helps the model. R1's answer: **don't use human CoT at all — let RL with
verifiable rewards discover it.**

## What it accomplished

### Chain-of-Thought (Wei 2022)
- Showed that prompting with step-by-step reasoning examples elicits reasoning in large
  (`>100B`) models, with large gains on GSM8K (grade-school math), SVAMP, MAWPS, CommonsenseQA,
  etc. — tasks where direct answering fails.
- Established CoT as the default reasoning prompting technique (and the foundation of
  self-consistency, least-to-most, tree-of-thoughts, etc.).
- Proved the *capability* to reason step-by-step is latent in large LLMs; CoT just surfaces it.

### DeepSeek-R1 (2025)
- **R1-Zero**: applied GRPO RL directly to the V3 base model with correctness + format rewards,
  no SFT-on-human-CoT. Reasoning **emerges** — the model learns to produce long
  ` think … /think ` traces, self-verify, backtrack, reflect, all without being shown how.
- **R1**: added a small cold-start SFT (seed reasoning data) before RL to fix R1-Zero's
  readability and language-mixing issues. This is the released model; competitive with o1 on
  math/code/reasoning benchmarks.
- **R1-Distilled**: distilled R1's reasoning outputs into small dense models
  (Qwen 1.5B–70B, Llama-3 8B/70B). The distilled models punch far above their size — direct
  evidence that *reasoning behavior is transferable via distillation*.
- Reset the field: "pure RL → emergent reasoning, then distill" became the default
  reasoning-training story for 2025.

## How it works

### Chain-of-Thought prompting

Two forms:

- **Few-shot CoT**: include `k` examples in the prompt, each with the question, a step-by-step
  reasoning trace, and the answer. The model follows the pattern on a new question.
- **Zero-shot CoT** (Kojima et al. 2022, [2205.11916](https://arxiv.org/abs/2205.11916)): just
  append "Let's think step by step." to the question. Surprisingly effective on large models.

The mechanism is in-context learning (1.3): the examples configure the model's behavior to
"produce reasoning before answering." The reasoning steps decompose the problem into easier
subproblems, each of which the model can solve more reliably than the whole — and the
intermediate tokens give the model more "compute" (more forward passes) per problem.

**Why it needs scale.** Small models can't reliably follow the CoT pattern — they imitate the
*form* of reasoning but make errors in the steps. Above ~100B, the model's latent capability is
enough that the elicited steps are usually correct. This "capability emerges with scale" finding
was later complicated (Schaeffer 2023) but the practical point holds.

### GRPO — RL without a critic

Standard PPO (used in RLHF, 4.3) needs a learned value function (critic) to estimate the
advantage (how much better than expected a given action was). For LLMs, the critic is another
model of the same size — expensive and unstable.

**GRPO (Group Relative Policy Optimization)** eliminates the critic by estimating the baseline
from a *group* of sampled responses:

1. For a prompt `x`, sample `G` responses `{y_1, …, y_G}` from the current policy.
2. Score each with the reward (correctness + format).
3. Compute advantages *relative to the group*: `A_i = (r_i - mean(r)) / std(r)`.
4. Update the policy with a PPO-style clipped objective, using these group-relative advantages.

No critic. The baseline is the group mean — cheap and adaptive. The only requirement is that the
reward is *verifiable* (you can objectively score correctness), which is why R1 focuses on
math/code first (those have verifiable answers) and is harder for open-ended tasks.

### R1-Zero: emergent reasoning

The remarkable result: with *just* GRPO on correctness rewards (no human CoT, no SFT), the model
*discovers* reasoning behaviors:

- It starts producing longer responses over training (the RL discovers that thinking longer
  helps correctness).
- It develops self-verification (re-checking intermediate steps), backtracking (abandoning a
  failed approach and trying another), and reflection.
- These are **emergent** — not specified by the reward or the data, just consequences of
  optimizing for correctness.

This is the strongest evidence yet that reasoning can be *elicited by RL* rather than *taught by
imitation*. The reward only says "be correct"; the model figures out that reasoning helps.

### R1: cold-start SFT, then RL again

R1-Zero's raw outputs are messy: language-mixing (Chinese/English mid-trace), poor formatting,
hard to read. R1 fixes this by:

1. **Cold-start SFT**: fine-tune on a *small* high-quality seed of reasoning data (long, readable,
   well-formatted CoT examples — much smaller than the huge corpora earlier approaches needed).
2. **RL again** (GRPO) on top of the cold-started model, with rewards that also include a
   language-consistency term.

The result (R1) keeps R1-Zero's reasoning quality but is readable and deployable.

### R1-Distilled: reasoning transfers

Take R1's reasoning traces (its ` think ` outputs on a large problem set) and SFT them into small
dense models (Qwen-1.5B/7B/14B/32B, Llama-3-8B/70B). The distilled models are remarkably strong
reasoners for their size — e.g. R1-Distill-Qwen-32B beats GPT-4o on some math benchmarks.

The implication: **the reasoning *behavior* is transferable via distillation**, even though the
recipe to *produce* it from scratch (large-scale RL) is expensive. This is why R1's impact is
outsized — every small model can be cheaply R1-distilled, democratizing reasoning capability.
(One nuance: distilled models don't improve much with further RL, suggesting distillation
transfers the *behavior* but not the *ability to self-improve* — an open research question.)

## Architecture diff

Reasoning is a *training* topic; the architecture is whatever Phase-3 model you started with
(DeepSeek-V3 for R1). The "diff" is in the training pipeline and the inference format:

| Aspect | CoT (prompting) | RLHF (4.3) | **R1 (reasoning RL)** |
|---|---|---|---|
| Training | none (in-context) | SFT → RM → PPO | (cold-start SFT →) GRPO RL |
| Reward signal | n/a | human/AI preferences | **verifiable correctness** (math, code) |
| Human CoT needed? | yes (few-shot examples) | no | **no** (emerges) |
| On/off-policy | n/a | off (DPO) / on (PPO) | **on-policy** (GRPO) |
| Inference format | CoT in prompt | direct answer | **` think ` trace, then answer** |

The ` think … /think ` trace format and the "reasoning token budget" are the new first-class
concerns — models are now served with an explicit reasoning phase and a configurable budget for
it (cf. Llama-Nemotron's reasoning toggle, 3.4).

## Why it mattered / legacy

- **Reasoning is now a training target, not just a prompting trick.** CoT (2022) showed models
  *can* reason; R1 (2025) showed you can *train* them to reason better. This is the
  reasoning-training paradigm shift of 2025.
- **GRPO made RL-on-LLM tractable.** By eliminating the critic, GRPO is cheap enough for
  large-scale reasoning RL. It's the key engineering trick; expect it (and variants) to be the
  default RL method for LLMs going forward.
- **Verifiable rewards + distillation democratize reasoning.** You don't need a huge human-CoT
  corpus (verifiable rewards replace it) and you don't need to run the expensive RL on every
  model (distillation transfers the behavior). The combination is why every small model got an
  R1-distilled reasoning variant in 2025.
- **The on-policy RL return.** DPO (4.3) had seemingly made RL unnecessary for alignment. R1
  showed RL is *essential* for reasoning — because reasoning requires *exploration* (discovering
  good reasoning traces), which off-policy DPO can't do. The field now uses both: DPO for
  instruction-following, GRPO-style RL for reasoning.

## Reproduction / verification notes

- CoT's gains reproduce robustly on large models; the scale-threshold finding (small models
  benefit less) also reproduces, modulo the "emergence is metric-artifact" caveat.
- R1 and the R1-Distilled models are **open weights** — their capabilities are directly
  verifiable, and the distilled small models' strong reasoning is real and reproducible.
- R1-Zero's "reasoning emerges from pure RL" reproduces in spirit in open re-implementations,
  though the *exact* emergent behaviors are sensitive to reward design, base model, and RL
  hyperparameters. The qualitative finding (RL elicits reasoning without CoT supervision) is
  robust.
- The "distilled models don't improve much with further RL" finding is from the R1 report and is
  an active research question; treat as preliminary.

## Figures

- [`reasoning.svg`](../../assets/svg/reasoning.svg) — CoT prompting vs the R1
  R1-Zero→R1→R1-Distilled pipeline, with GRPO.

## Related in this repo

- The base model R1 is trained from: [DeepSeek-V3 (3.1)](../../03-lab-architectures/02-deepseek/).
- The alignment backdrop (why DPO wasn't enough for reasoning): [Alignment (4.3)](../03-alignment/).
- The efficient-reasoning follow-up: [Llama-Nemotron (3.4)](../../03-lab-architectures/03-nvidia/).
- The in-context-learning foundation: [GPT-3 (1.3)](../../01-foundations/04-gpt-family/).
