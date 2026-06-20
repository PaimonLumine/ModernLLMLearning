# Speculative Decoding — Medusa & EAGLE

> **Module 5.4** · The inference-time attack on the **sequential bottleneck**: autoregressive
> decoding emits one token per forward pass, so generating `N` tokens takes `N` passes. Speculative
> decoding predicts several future tokens cheaply, then **verifies them in one forward pass** of the
> full model — accepting the correct ones and resampling where wrong. Net: fewer forward passes per
> generated token, lossless if done right.

**Papers (local in `./papers/`):**
- Cai, Li, Geng, Peng, Lee, Chen, Dao — *Medusa: Simple LLM Inference Acceleration Framework with
  Multiple Decoding Heads*, 2024. ArXiv [2401.10774](https://arxiv.org/abs/2401.10774)
- Li et al. — *EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty*, 2024.
  ArXiv [2401.15077](https://arxiv.org/abs/2401.15077)

> **Source:** abstracts of [2401.10774](https://arxiv.org/abs/2401.10774) and
> [2401.15077](https://arxiv.org/abs/2401.15077), read in full.

---

## TL;DR (from the abstracts)

**Medusa**: "augments LLM inference by adding extra decoding heads to predict multiple subsequent
tokens in parallel. Using a tree-based attention mechanism, Medusa constructs multiple candidate
continuations and verifies them simultaneously in each decoding step." Two fine-tuning variants:
Medusa-1 (frozen backbone, "lossless inference acceleration," **>2.2× speedup**) and Medusa-2
(joint fine-tune, "2.3–3.6× speedup" with a recipe preserving backbone capability).

**EAGLE**: "reconsiders speculative sampling" with two observations — "autoregression at the
feature (second-to-top-layer) level is more straightforward than at the token level," and "the
inherent uncertainty in feature-level autoregression constrains its performance." EAGLE resolves
the uncertainty "by incorporating a token sequence advanced by one time step." Result: for
LLaMA2-Chat 70B, "**2.7×–3.5× latency speedup**, doubled throughput, while maintaining the
distribution of the generated text" (lossless).

## The problem before

Autoregressive decoding (1.0) is **inherently sequential**: token `t+1` needs token `t`'s output.
Each step loads the full model weights from HBM to compute one token — decode is
memory-bandwidth-bound (5.3), so most of the GPU's compute sits idle. The latency is `N` forward
passes for `N` tokens, with each pass underutilizing the hardware.

**Speculative decoding** (Leviathan et al. 2023, Chen et al. 2023 — the foundational variant not
covered here) reframes this: have a small **draft model** propose `k` tokens, then run the full
model once to **verify** all `k` in parallel (the verification is a single forward pass over the
proposed sequence). Accept the longest correct prefix; resample from the first mismatch. This is
**lossless** (the output distribution matches the full model's) and turns `N` passes into ~`N/k_avg`
passes if the draft is usually right.

The obstacle: you need a draft model, which is extra parameters and engineering. **Medusa and
EAGLE are two ways to get the draft "for free"** — without a separate model.

## How it works

### Medusa — extra decoding heads (no separate draft model)

Per the abstract, Medusa "augments LLM inference by adding extra decoding heads to predict
multiple subsequent tokens in parallel." Instead of a separate draft *model*, Medusa adds `k`
lightweight **prediction heads** to the frozen (or jointly-tuned) backbone:

- Head 1 predicts token `t+1` (the next token, like the normal LM head).
- Head 2 predicts token `t+2` (given the same hidden state at `t`).
- ... Head `k` predicts token `t+k`.

So in *one* forward pass at position `t`, you get `k` candidate future tokens. But these are
independent predictions (head 2 doesn't see head 1's output), so they may be inconsistent.
Medusa handles this with **tree-based attention**: "constructs multiple candidate continuations"
(tree of possible token sequences) "and verifies them simultaneously in each decoding step" —
i.e. the tree is verified by one forward pass of the full model, accepting the longest consistent
prefix.

**Medusa-1 vs. Medusa-2** (per the abstract):
- **Medusa-1**: "directly fine-tuned on top of a frozen backbone LLM" → "lossless inference
  acceleration," >2.2× speedup. The backbone is untouched, so outputs match exactly.
- **Medusa-2**: "fine-tuned together with the backbone LLM" → better head accuracy, 2.3–3.6×
  speedup, but "needs a special training recipe that preserves the backbone model's capabilities"
  (so it's no longer strictly lossless, but the recipe keeps quality).

Extensions mentioned: "self-distillation to handle situations where no training data is
available" and "a typical acceptance scheme to boost the acceptance rate."

### EAGLE — draft at the feature level

EAGLE's two observations (from the abstract):

1. **"Autoregression at the feature (second-to-top-layer) level is more straightforward than at
   the token level."** Predicting the *next hidden state* (a continuous feature vector) is easier
   than predicting the *next token* (a discrete choice) — features are smoother and more
   predictable. So EAGLE's draft operates on features, not tokens.
2. **"The inherent uncertainty in feature-level autoregression constrains its performance."**
   Even features are uncertain (the next hidden state depends on the actual next token, which
   isn't known yet). This uncertainty caps how well a feature-level draft can do.

EAGLE's fix: "incorporating a token sequence advanced by one time step" — feed the draft the
*actual* previous token (one step ahead of where a naive feature predictor would be), which
"effectively resolves the uncertainty, enabling precise second-to-top-layer feature prediction
with minimal overhead." The draft predicts the next feature, which maps to a token, verified by
the full model.

Result: "2.7×–3.5× latency speedup, doubled throughput, while maintaining the distribution of the
generated text" — i.e. **lossless** (distribution-preserving), for LLaMA2-Chat 70B and
Mixtral 8x7B.

## Architecture diff

| Aspect | Classic spec. decoding | **Medusa** | **EAGLE** |
|---|---|---|---|
| Draft source | separate small model | **extra heads on the backbone** | **feature-level draft head** |
| Extra params | full draft model | `k` small heads | one feature-prediction head |
| Draft level | token | token (per-head) | **feature (second-to-top-layer)** |
| Verification | tree, one forward pass | tree-attention, one pass | one pass |
| Lossless? | yes (rejection sampling) | Medusa-1 yes; Medusa-2 ~yes (recipe) | **yes (distribution-preserving)** |
| Speedup | varies | 2.2–3.6× | 2.7–3.5× |

## Where it sits in the curriculum

- **MTP (3.1, DeepSeek-V3) is the training-time version of this.** DeepSeek-V3's multi-token
  prediction heads, trained during pretraining, double as a speculative-decoding draft model at
  inference — exactly the Medusa pattern, but the heads were trained with the model rather than
  added after. This is a direct architecture↔serving link: an architectural choice (MTP) pays off
  in the serving layer (free speculative decoding).
- Speculative decoding addresses the **sequential latency** bottleneck that chunked prefill
  (5.3) doesn't — 5.3 fixes *throughput* (batch efficiency); 5.4 fixes *per-request latency*
  (fewer passes per token).
- The verification step uses the full model's forward pass, which still goes through the
  attention kernel (2.4, 5.5) and KV cache (5.1) — speculative decoding composes with all the
  other serving layers.

## Reproduction / verification notes

- Both Medusa and EAGLE are open-source and the speedups reproduce on the stated models.
- "Lossless" means the output *distribution* matches — individual outputs differ in sampling
  order but converge in distribution. Verify on your quality metrics, not just latency.
- Speedup depends on draft accuracy (how many tokens are accepted), which varies by task —
  repetitive/structured text accepts more; creative/divergent text accepts less.

## Related in this repo

- The training-time counterpart: [MTP in DeepSeek-V3 (3.1)](../../03-lab-architectures/02-deepseek/).
- The sequential decode bottleneck: [Transformer anatomy (1.0)](../../01-foundations/02-transformer-anatomy/).
- The serving stack this fits into: [vLLM (5.1)](../01-vllm-pagedattention/),
  [scheduling (5.3)](../03-scheduling-chunked-prefill/).
