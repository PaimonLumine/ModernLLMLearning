# Positional Encoding — RoPE and ALiBi

> **Module 2.3 ⭐** · Attention is permutation-equivariant, so position must be injected
> somewhere. The 2017 answer (add a fixed sinusoid to the input) was replaced by two ideas that
> both encode **relative** position: **RoPE** (rotate Q and K) and **ALiBi** (bias the attention
> scores by distance). RoPE won the adoption war and is in essentially every 2022+ LLM.

**Papers (local in `./papers/`):**
- Su, Lu, Pan, Murtadha, Wen, Liu — *RoFormer: Enhanced Transformer with Rotary Position
  Embedding*, 2021. ArXiv [2104.09864](https://arxiv.org/abs/2104.09864)
- Press, Smith, Lewis — *Train Short, Test Long: Attention with Linear Biases Enables Input
  Length Extrapolation*, ICLR 2022. ArXiv [2108.12409](https://arxiv.org/abs/2108.12409)

![diagram](../../assets/svg/positional-encoding.svg)

---

## TL;DR

- **RoPE** rotates the query and key vectors in each 2-D sub-plane of every attention head by an
  angle proportional to the token's absolute position. The clever part: when you take the inner
  product `q̃·k̃`, the rotations combine into a single rotation by **the difference** of
  positions — so attention scores depend only on *relative* position, automatically. No extra
  parameters, decays naturally with distance, and (with the YaRN extension) extrapolates to
  contexts far longer than training. **This is the universal default.**
- **ALiBi** skips embeddings entirely and adds a per-head, distance-proportional negative bias
  directly to the attention logits: `softmax(QKᵀ − m·|i−j|)`. It extrapolates to longer contexts
  *even more cleanly* than vanilla RoPE, but lost the adoption war — RoPE + YaRN became the
  standard long-context recipe.

## The problem before

The original Transformer (1.1) added a **sinusoidal** position vector to the input embeddings.
This encodes **absolute** position. It has two weaknesses:

1. **Weak extrapolation**: a model trained on 2k tokens degrades badly at 4k — the sinusoid
  values at unseen positions are out of distribution.
2. **Position injected once, at the bottom**: the PE has to survive `n_layers` of transformations
  to influence attention. By 2020 a consensus had formed that **relative** position (token A is 3
  tokens after token B) is what attention actually wants, and that injecting it *at the attention
  layer* (rather than the input) is cleaner.

T5 (1.4) used a learned relative-position bias bucket; that worked but added parameters and a
max-distance cutoff. RoPE and ALiBi are the two clean solutions that emerged in 2021.

## What it accomplished

### RoPE
- Encodes **relative position with zero extra parameters** — the rotation matrices are fixed
  functions of position.
- Empirically matches or beats learned relative PE at the same quality, with simpler
  implementation and no max-distance hyperparameter.
- Combined with **YaRN** (Peng et al. 2023) and **NTK-aware** scaling, became the standard way
  to extend a 4k-context model to 32k–1M tokens at inference (used by Llama, Qwen, DeepSeek,
  GLM, …).

### ALiBi
- Demonstrated **train-short-test-long**: a model trained on 1024 tokens performs *as well* on
  2048+ tokens with no fine-tuning, because the distance bias generalizes trivially.
- Showed you can throw out position embeddings entirely — the bias alone suffices.

## How it works

### RoPE — rotary position embedding

**Setup.** Within a single attention head, write the `d_k`-dimensional query/key as `d_k/2`
pairs. For each pair `(q_{2i}, q_{2i+1})` at position `pos`, apply a 2-D rotation by angle
`θ_i · pos`:

$$\tilde{q}_{2i} = q_{2i}\cos(\theta_i \cdot pos) - q_{2i+1}\sin(\theta_i \cdot pos)$$
$$\tilde{q}_{2i+1} = q_{2i}\sin(\theta_i \cdot pos) + q_{2i+1}\cos(\theta_i \cdot pos)$$

where the per-pair frequency is `θ_i = base^{-2i/d_k}` (typically `base = 10000`). Do the same
for `k` at position `pos'`. Stack these into a block-diagonal rotation matrix `R_pos`.

**The magic.** The attention score between the query at `pos` and the key at `pos'` is:

$$\tilde{q}^\top \tilde{k} = q^\top R_{pos}^\top R_{pos'} k = q^\top R_{pos' - pos} k$$

because rotation matrices compose: `R_posᵀ R_pos' = R_{pos'−pos}`. **The attention score depends
only on the relative position `(pos' − pos)`**, even though we applied *absolute* rotations. This
is the whole pitch of RoPE in one line.

**Why the geometric frequency?** High-frequency pairs (`θ_i ≈ 1`) rotate fast — they encode
fine-grained local position. Low-frequency pairs (`θ_i ≈ 0`) rotate slowly — they encode
coarse long-range position. The geometric schedule gives the model a multi-scale "ruler" of
position, analogous to sinusoidal PE but now multiplicative on Q/K.

**Decay with distance.** Because a fixed `q, k` rotated by increasing relative offsets eventually
decorrelates (the inner product averages over many rotation frequencies), RoPE naturally
*down-weights far-apart tokens* — a soft inductive bias toward locality, without a hard cutoff.

### Long-context extension: YaRN / NTK-aware scaling (key for Phase 3)

A RoPE model trained at context `L_train` degrades at `L_test > L_train` because the rotation
angles `θ_i · L_test` exceed anything seen in training. The fix is to **rescale the frequencies**
so the angle range at `L_test` matches training:

- **NTK-aware**: increase `base` so the low-frequency pairs (which matter most at long range)
  rotate more slowly. Cheap, single-hyperparameter.
- **YaRN** (Peng 2023): a more careful piecewise rescaling of the frequency spectrum, plus a
  temperature adjustment on the attention softmax. The default recipe in Llama-3 / Qwen2.5 /
  DeepSeek-V3 for going from 4k → 32k–128k.

This is why essentially every modern long-context LLM is "RoPE + some YaRN-like extension" rather
than ALiBi: the extension toolkit around RoPE is more mature.

### ALiBi — attention with linear biases

No position embeddings at all. Modify the attention *logits* directly:

$$\text{Attn}(Q,K,V) = \text{softmax}\!\left(QK^\top - m_h \cdot |i - j|\right) \cdot V$$

where `m_h` is a **per-head** scalar slope, usually chosen geometrically (`m_h = 1/2^{h}` for the
`h`-th head). The bias is negative and grows with distance, so distant keys are penalized — a
harder locality bias than RoPE's soft decay.

**Why it extrapolates:** `|i − j|` has no "unseen values" — a distance of 2000 looks just like a
distance of 1000, only larger. There is no distribution shift at longer context, hence the clean
extrapolation. RoPE, by contrast, has *rotations* at unseen angles, which is why it needs YaRN.

## Architecture diff

| Method | Where injected | Position type | Params added | Extrapolation | Adoption (2025) |
|---|---|---|---|---|---|
| Sinusoidal | input embeddings (additive) | absolute | 0 | poor | legacy only |
| Learned absolute | input embeddings | absolute | `L_max·d` | none beyond `L_max` | BERT, GPT-1/2 (legacy) |
| T5 relative bias | attention logits (bucketed) | relative (bucketed) | per-head table | bucket cutoff | legacy |
| **RoPE** | **Q, K (multiplicative rotation)** | **relative (emergent)** | **0** | **good with YaRN** | **universal** |
| ALiBi | attention logits (additive) | relative (continuous) | per-head `m_h` | excellent | rare in 2024+ flagships |

## Why RoPE won (and ALiBi didn't, despite cleaner extrapolation)

This is worth being explicit about, because it's a common point of confusion:

1. **Base quality.** RoPE slightly beats ALiBi at matched training context in most ablations; the
   soft multi-scale decay is a better inductive bias than ALiBi's hard linear penalty for most
   language tasks.
2. **The extension toolkit.** Once YaRN/NTK made RoPE extrapolate well enough, ALiBi's one
   advantage (clean extrapolation) was neutralized — and RoPE's better base quality then dominated.
3. **Ecosystem lock-in.** Llama-2 chose RoPE; everyone fine-tuning or building on Llama inherited
   it; the kernel support, the long-context tricks, and the fine-tuning corpora all accreted
   around RoPE. By 2024 it was the path of least resistance.

ALiBi is not *wrong* — it's a clean idea that happens to have lost. A few models still use it or
variants (e.g. some Mamba-hybrid attention layers, some encoder models).

## Why it mattered / legacy

- **RoPE is in every decoder-only LLM you use.** Llama, Qwen, DeepSeek, GLM, Mistral, Gemma,
  Phi — all RoPE. If you understand RoPE + YaRN, you understand the position handling of every
  Phase-3 model.
- **The "relative position is what attention wants" thesis is now consensus.** Both surviving
  methods encode relative position; absolute PE is a historical artifact.
- **Long-context is a RoPE-extension story.** When a model card says "1M context," the
  mechanism is almost always "RoPE + YaRN/NTK + interpolated fine-tune." This is the lever labs
  pull to ship long-context models without retraining from scratch.

## Reproduction notes

- RoPE's relative-position property is a mathematical identity, not an empirical claim — it
  reproduces by construction.
- The base-quality comparison vs ALiBi is empirical and somewhat task-dependent; the
  *extrapolation* claims for both reproduce cleanly.
- YaRN's extension numbers reproduce in Llama-2/3 fine-tunes. Specific long-context benchmark
  numbers (Needle-in-Haystack etc.) are sensitive to the fine-tune mix and should be treated as
  "lab-reported" rather than universal.

## Figures

- [`positional-encoding.svg`](../../assets/svg/positional-encoding.svg) — sinusoidal vs RoPE vs
  ALiBi, with the key RoPE identity and the extrapolation ranking.

## Related in this repo

- The attention RoPE modifies: [Attention Is All You Need (1.1)](../../01-foundations/01-attention-is-all-you-need/).
- The long-context story continues in: [DeepSeek MLA (3.1)](../../03-lab-architectures/02-deepseek/),
  [MiniMax-01 (3.5)](../../03-lab-architectures/05-minimax/).
