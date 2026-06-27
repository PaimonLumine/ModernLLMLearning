# Speculative Decoding — Medusa, EAGLE & DSpark

> **Module 5.4** · The inference-time attack on the **sequential bottleneck**: autoregressive
> decoding emits one token per forward pass, so generating `N` tokens takes `N` passes. Speculative
> decoding predicts several future tokens cheaply, then **verifies them in one forward pass** of the
> full model — accepting the correct ones and resampling where wrong. Net: fewer forward passes per
> generated token, lossless if done right. The 2024 papers (Medusa, EAGLE) proved the idea; **DSpark
> (2026)** is the production-scale next step, addressing the two bottlenecks that surface once you
> try to deploy long draft blocks under live traffic: *suffix decay* (draft quality) and
> *verification waste* (system throughput).

**Papers (local in `./papers/`):**
- Cai, Li, Geng, Peng, Lee, Chen, Dao — *Medusa: Simple LLM Inference Acceleration Framework with
  Multiple Decoding Heads*, 2024. ArXiv [2401.10774](https://arxiv.org/abs/2401.10774)
- Li et al. — *EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty*, 2024.
  ArXiv [2401.15077](https://arxiv.org/abs/2401.15077)
- Cheng, Yu, Shao, Li, Xiong et al. (Peking University & DeepSeek-AI) — *DSpark:
  Confidence-Scheduled Speculative Decoding with Semi-Autoregressive Generation*, 2026.
  *(Not on arXiv at time of writing — PDF-sourced; checkpoints on HuggingFace, training code as
  `DeepSpec`.)* Local: [`papers/cheng2026-dspark-confidence-scheduled-speculative-decoding.pdf`](./papers/cheng2026-dspark-confidence-scheduled-speculative-decoding.pdf)

> **Source:** abstracts of [2401.10774](https://arxiv.org/abs/2401.10774) and
> [2401.15077](https://arxiv.org/abs/2401.15077), read in full; for DSpark, the full PDF (read in
> full before writing — it is not arXiv-listed, so the PDF is the primary source).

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

**DSpark** (2026, the production-scale step): unifies "high-throughput parallel generation with
adaptive, load-aware verification." Two mechanisms — (1) a **semi-autoregressive** drafter that
keeps a parallel backbone (so draft latency is ~independent of block size) but appends a
*lightweight sequential head* (Markov or RNN) to inject intra-block dependencies and stop the
"suffix decay" that plagues pure parallel drafters; (2) **confidence-scheduled verification**,
where a calibrated confidence head estimates per-position prefix-survival probability and a
hardware-aware scheduler dynamically trims the verification length per request against the
engine's live throughput profile. Deployed in the **DeepSeek-V4** serving system under live
traffic, DSpark accelerates per-user generation **60%–85% (V4-Flash)** and **57%–78% (V4-Pro)**
over the prior MTP-1 baseline at matched throughput, and stays lossless.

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

| Aspect | Classic spec. decoding | **Medusa** | **EAGLE** | **DSpark** |
|---|---|---|---|---|
| Draft source | separate small model | **extra heads on the backbone** | **feature-level draft head** | **parallel backbone + lightweight sequential head** (semi-AR) |
| Draft latency vs block size | `∝ γ` (autoregressive) | ~independent of γ (parallel heads) | `∝ γ` (sequential feature AR) | ~independent of γ (parallel backbone; serial head is `≪` parallel) |
| Intra-block dependency | yes (sequential) | **no** (independent heads) | yes (sequential) | **partly** — injected by the cheap serial head |
| Verification length | fixed | fixed / tree | fixed | **dynamic, per-request, load-aware** (confidence-scheduled) |
| Lossless? | yes (rejection sampling) | Medusa-1 yes; Medusa-2 ~yes (recipe) | **yes (distribution-preserving)** | **yes** (causality-preserving scheduler; exact target distribution) |
| Scale evaluated | varies | 2.2–3.6× | 2.7–3.5× | +30% accepted length vs EAGLE/DFlash offline; 60–85% per-user speedup in V4 production |

## DSpark — semi-autoregressive generation + confidence-scheduled verification

> Source: full PDF of *DSpark: Confidence-Scheduled Speculative Decoding with Semi-Autoregressive
> Generation* (Cheng et al., 2026), read in full before writing. The paper is **not on arXiv** at
> time of writing (verified via the arXiv API); the PDF is the primary source. Checkpoints are on
> HuggingFace and the training code is released as `DeepSpec`. Treat benchmark/speedup numbers as
> **self-reported**.

### What it accomplished (per the paper)

The paper frames speculative decoding around the per-token latency identity
`L = (T_draft + T_verify) / τ` (draft time + verify time, divided by accepted-token count). The
two 2024 drafters each optimize one term: autoregressive drafters (EAGLE-line) get high `τ` but
pay `T_draft ∝ γ`; parallel drafters collapse `T_draft` to one pass but lose `τ` because each
position is predicted *independently* (no inter-token dependency → "suffix decay"). DSpark attacks
both:

- **Draft quality (τ).** A *semi-autoregressive* architecture: a heavy **parallel backbone**
  (instantiated as DFlash) produces all γ base logits in one forward pass, then a *lightweight
  **sequential head*** injects intra-block dependency. Per the paper this "mitigates suffix decay"
  while keeping draft latency "nearly independent of γ." Offline, across Qwen3-{4B,8B,14B},
  DSpark improves macro-average accepted length over the autoregressive **Eagle3** by **30.9%,
  26.7%, 30.0%** and over the parallel **DFlash** by **16.3%, 18.4%, 18.3%**, respectively (Table 1).
- **System efficiency (T_verify).** **Confidence-scheduled verification**: a confidence head
  estimates each position's conditional survival probability; a **hardware-aware prefix scheduler**
  dynamically trims the per-request verification length against a *profiled* engine throughput
  curve `SPS(B)`, "routing target verification budget only toward tokens with the highest expected
  return." This stops the throughput collapse that fixed-length verification causes under high
  concurrency.
- **Production result (the headline).** Deployed in the **DeepSeek-V4** serving system under live
  traffic, vs. the prior **MTP-1** production baseline: DSpark accelerates per-user generation by
  **60%–85% (V4-Flash)** and **57%–78% (V4-Pro)** at matched aggregate throughput, and — critically
  — avoids the throughput cliff under strict interactivity SLAs (e.g. 120 tok/s/user for Flash, 50
  for Pro) where the single-token baseline degrades severely, "shifting the Pareto frontier."

A key conceptual point the paper makes about *why* parallel generation can beat autoregression:
speculative decoding is a **strict prefix-survival** process, so **position 1 carries the highest
leverage** — a rejection there invalidates the whole block. Parallel drafters can afford *deeper*
networks (their `O(1)` latency vs the autoregressive `O(γ)`), giving a large position-1 accuracy
margin that disproportionately boosts accepted length, even though they decay later in the block.
DSpark's design is explicitly "combine the high initial-token capacity of parallel models with the
suffix coherence of autoregressive models."

### How it works (per the paper)

**1. Semi-autoregressive generation (§3.1).** Split drafting into two stages:

- *Parallel stage* — the backbone runs one forward pass over the whole block, producing hidden
  states `h_1…h_γ` and base logits `U_1…U_γ`. (Minor DFlash modification: treat the anchor token
  itself as the first prediction position, so γ input tokens yield γ logits.)
- *Sequential stage* — supplement the base logits with a *prefix-dependent transition bias*
  `B_k(x_0, x_<k, x_k)`, inducing a causal block distribution by autoregressive factorization
  `P(X|x_0) = ∏ p_k(x_k | x_0, x_<k)`, where
  `p_k(v|…) = softmax(U_k(v) + B_k(…))`. Because sampling is left-to-right, this block must be
  computationally *lightweight* (`T_sequential ≪ T_parallel`) so overall draft latency stays
  dominated by the parallel stage. Two instantiations:
  - **Markov head** (default) — `B_k` depends only on the immediately preceding token, approximated
    by a low-rank `V×V` factorization `B = W_1 W_2` (rank `r=256`): given `x_{k-1}`,
    `B(x_{k-1}, ·) = W_1[x_{k-1}] · W_2`. A lookup + projection; cheap even for large vocabularies.
  - **RNN head** — maintains a recurrent state `s_k` accumulating the full prefix within a block,
    via a gated update over `[s_{k-1}; W_1[x_{k-1}]; h_k]`. The paper reports the RNN head gives
    only marginal gains over the Markov head (mainly at longer block sizes) and is harder to
    deploy, so the **Markov head is the default**.

**2. Confidence head + calibration (§3.2.1).** A lightweight linear+sigmoid head outputs
`c_k ∈ (0,1)` — the *conditional* probability that position `k`'s draft token survives target
verification *given all preceding tokens were accepted*. Supervision target is the analytical
per-step acceptance rate `c*_k = 1 − ½‖p_d_k − p_t_k‖₁` (total-variation distance between draft and
target distributions). Because the scheduler needs the *absolute magnitudes* of cumulative survival
probabilities (not just rankings), and neural estimates are overconfident, DSpark adds **Sequential
Temperature Scaling (STS)**: on a held-out set, calibrate the cumulative product `∏_{i≤k} c_i`
left-to-right with a 1D grid search per position (order-preserving, so rankings are untouched),
dropping ECE from ~3–8% to ~1%.

**3. Hardware-aware prefix scheduler (§3.2.2).** Verification-length selection is formulated as a
**global throughput-maximization** problem. For a batch of `R` requests: survival probability of
position `j` is the cumulative product `a_{r,j} = ∏_{i≤j} c_{r,i}` (monotonically non-increasing);
batch size `B = Σ(1+ℓ_r)`; expected accepts `τ = Σ(1 + Σ a_{r,j})`; engine throughput `SPS(B)` is
profiled once at init. Maximize `Θ = τ · SPS(B)`. The monotonicity of `a_{r,j}` makes a **greedy**
solution exact under a smooth/unimodal capacity curve: globally sort all prefix extensions by
`a_{r,j}`, admit in order, and stop when throughput drops (Algorithm 1).

**Losslessness.** Speculative decoding requires the *non-anticipating* property: admission
decisions must not depend on future candidate tokens. Because the confidence head uses the previous
*sampled* token, computing the next `a_{r,k+1}` would leak `x_{r,k}` into the step-`k` admission
decision — a causality violation (the paper gives a concrete counterexample in Appendix A). The
synchronous scheduler avoids this by **early-stopping** the greedy search at the first throughput
drop, so the truncation depends only on the prefix processed up to that step.

**4. Production adaptation (§5.2) — the part that makes it deployable.** The clean Algorithm 1
clashes with real infrastructure on two fronts, and the paper is explicit about the engineering
compromises:

- *Discrete, jagged `SPS(B)`* (not smooth/unimodal) and *continuous CUDA-graph replay / Zero-Overhead
  Scheduling (ZOS)*, which requires the next step's batch size to be known *before* the current
  step finishes (synchronous scheduling would stall the GPU).
- The fix: run the scheduler **asynchronously**. Candidate tokens in the *current* step are still
  strictly sorted by their up-to-date cumulative confidence; but the **dynamic truncation length
  (batch-capacity limit `K`) is approximated using the confidence outputs from two steps prior**.
  This casts admission as a dynamic **top-K selection** (rank-preserving: most-confident tokens are
  always prioritized) and fully hides scheduling latency for ZOS. Crucially, because the
  retrospective search now evaluates only *historical* (two-steps-prior) predictions, it is
  causally isolated from the current token `x_{r,k}` — so the early-stopping break can be *removed*
  (enabling an unconstrained global search over hardware cliffs) **without** breaking losslessness.
  The paper calls this "asynchronous design forms a causal barrier."

- *Variable-length execution* (§5.3): the dynamic scheduler routes variable verification lengths,
  which standard decode kernels (optimized for fixed query lengths) handle poorly. The fix decouples
  physical execution from logical sequence tracking — all tokens across requests are flattened and
  processed identically, with intra-sequence dependencies conveyed via a marker tensor in the sparse
  attention implementation. On DeepSeek-V4 specifically, "only the index-attention and compress
  kernels require modification."

**Training (§3.3).** Target model frozen; drafter shares (frozen) embedding + LM head. Three losses,
all position-weighted by `w_k = exp(−(k−1)/γ)` (earlier positions matter more under prefix
verification): cross-entropy `L_ce`, a **distribution-matching TV loss** `L_tv` (minimizing
`‖p_d − p_t‖₁` directly maximizes acceptance rate), and a confidence BCE loss `L_conf`. Weights
`α_ce=0.1, α_tv=0.9, α_conf=1.0`. Two training-side system optimizations in HAI-LLM: communicate
target *hidden states* (not full `V≈10⁵`-vocab logits) across workers and project the LM head
locally on sampled positions; and **anchor-bounded sequence packing** (token-level attention indices)
to decouple drafter cost from target context length.

### What DSpark is — and is not

> **Placement note.** DSpark is a **serving-system drafter**, not a base model. The released
> `DeepSeek-V4-Flash-DSpark` / `DeepSeek-V4-Pro-DSpark` checkpoints are **DSpark drafter models
> co-deployed *with* the existing V4-Flash/V4-Pro (preview) base models** — the paper states this
> directly ("The DSpark draft models are co-deployed with the preview versions of DeepSeek-V4-Flash
> and DeepSeek-V4-Pro"). So DSpark lives here in the serving module (5.4), with a cross-reference
> from the DeepSeek lab module (3.1). It does *not* change the V4 base architecture, and the
> `…-DSpark` suffix denotes the drafter, not a new model generation.

### Where it sits in the curriculum

- **MTP (3.1, DeepSeek-V3) is the training-time version of this.** DeepSeek-V3's multi-token
  prediction heads, trained during pretraining, double as a speculative-decoding draft model at
  inference — exactly the Medusa pattern, but the heads were trained with the model rather than
  added after. This is a direct architecture↔serving link: an architectural choice (MTP) pays off
  in the serving layer (free speculative decoding). DSpark is the *production successor* to
  DeepSeek's MTP-1 serving baseline — the paper notes MTP-1 "was historically maintained in
  production because deploying a static multi-token drafter (e.g. MTP-3/5) strictly degrades
  aggregate throughput under high concurrency," and DSpark's load-aware scheduling is what finally
  makes larger draft blocks safe to deploy.
- Speculative decoding addresses the **sequential latency** bottleneck that chunked prefill
  (5.3) doesn't — 5.3 fixes *throughput* (batch efficiency); 5.4 fixes *per-request latency*
  (fewer passes per token). DSpark explicitly co-optimizes both at once (per-user speed *and*
  aggregate throughput), and its hardware-aware scheduler is a direct relative of the
  load-aware scheduling theme in 5.3.
- The verification step uses the full model's forward pass, which still goes through the
  attention kernel (2.4, 5.5) and KV cache (5.1) — speculative decoding composes with all the
  other serving layers. DSpark's variable-length routing even required kernel-level changes
  (index-attention / compress kernels on V4), tying back to 5.5.
- DSpark is a **2026 convergence point**: semi-autoregressive / hybrid drafting (parallel +
  sequential) and load-aware, confidence-scheduled verification are the post-Medusa/EAGLE frontier.
  The non-anticipating/causality analysis is the rigorous version of "how to prune adaptively
  *without* breaking losslessness."

## Reproduction / verification notes

- Both Medusa and EAGLE are open-source and the speedups reproduce on the stated models.
- "Lossless" means the output *distribution* matches — individual outputs differ in sampling
  order but converge in distribution. Verify on your quality metrics, not just latency.
- Speedup depends on draft accuracy (how many tokens are accepted), which varies by task —
  repetitive/structured text accepts more; creative/divergent text accepts less.
- **DSpark** artifacts are open-sourced (checkpoints on HuggingFace, `DeepSpec` training repo
  including Eagle3, DFlash, DSpark). The offline accepted-length gains and the production
  speedups (60–85% / 57–78%) are **self-reported** by DeepSeek under their live traffic and engine
  configuration; the production numbers in particular are not independently reproducible without
  their serving stack. The paper is **not arXiv-listed** at time of writing (verified via the API);
  the local PDF is the primary source. The losslessness argument (causal barrier via two-steps-prior
  approximation) is a theoretical claim backed by an Appendix-A counterexample for the naive case.

## Related in this repo

- The training-time counterpart and the production base models: [DeepSeek — V3 (MTP) & V4 (3.1)](../../03-lab-architectures/02-deepseek/).
- The sequential decode bottleneck: [Transformer anatomy (1.0)](../../01-foundations/02-transformer-anatomy/).
- The serving stack this fits into: [vLLM (5.1)](../01-vllm-pagedattention/),
  [scheduling (5.3)](../03-scheduling-chunked-prefill/), [attention kernels (5.5)](../05-attention-kernels/).
