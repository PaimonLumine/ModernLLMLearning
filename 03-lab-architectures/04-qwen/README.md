# Qwen — Qwen, Qwen2, Qwen2.5, Qwen3 (dense + MoE)

> **Module 3.3** · Alibaba's Qwen family. Qwen3's contribution is a **unified thinking/non-thinking
> mode** (one model serves both chat and reasoning) plus a **thinking-budget mechanism** — a
> clean answer to the "do I emit a long reasoning trace or answer directly?" question that
> Llama-Nemotron (3.4) and GLM-4.5 (3.6) also tackle.

**Papers (local in `./papers/`):**
- Bai, Jin, Shi, … — *Qwen Technical Report*, 2023. ArXiv
  [2309.16609](https://arxiv.org/abs/2309.16609)
- Yang, An, Pan, … — *Qwen2 Technical Report*, 2024. ArXiv
  [2407.10671](https://arxiv.org/abs/2407.10671)
- Yang et al. — *Qwen3 Technical Report*, 2025. ArXiv
  [2505.09388](https://arxiv.org/abs/2505.09388)

---

## TL;DR

Qwen is Alibaba's decoder-only LLM family. Its architectural significance is **not a single
novel component** (it uses the off-the-shelf Phase-2 stack) but the demonstration that this
stack, trained carefully on a large multilingual + code + math corpus and aligned well, produces
frontier-competitive open models in both dense (0.5B–72B) and MoE (Qwen2.5-MoE, A14B) variants,
with long context (up to 1M in Qwen2.5). If you want to know what "the default modern recipe"
looks like absent a lab-specific twist, Qwen is it.

## The problem before / what it accomplished

By mid-2023 the open-weights frontier was Llama-2 (dense, 7B/13B/70B, 4k context, GQA). Qwen-1
(Sept 2023) shipped a competitive dense family (1.8B–72B) with notably **better multilingual**
(especially Chinese) and **code/math** performance, and longer context. Qwen2 (July 2024)
consolidated the recipe: GQA across all sizes, YaRN-extended context, a clean MoE variant
(Qwen2-57B-A14B), and a Mixture-of-Roles alignment approach. Qwen2.5 (late 2024) pushed context
to 128k (and 1M experimentally) and added a much larger MoE (Qwen2.5-MoE, 232B/A22B).

## How it works — the stack

Qwen2's per-layer block is *exactly* the Phase-2 default assembled:

| Component | Choice | Module |
|---|---|---|
| Shape | decoder-only, CLM | 1.3 |
| Norm | RMSNorm, pre-LN | 2.1 |
| Activation | SwiGLU, `d_ff ≈ 2.67·d` | 2.2 |
| PE | RoPE | 2.3 |
| Attention | GQA (`n_kv_heads < n_heads`) | 2.4 |
| Attention kernel | FlashAttention-2 | 2.4 |
| FFN (dense variant) | single SwiGLU FFN | 2.2 |
| FFN (MoE variant) | fine-grained + shared-expert MoE (cf. DeepSeekMoE, 2.5) | 2.5 |

This is the point: Qwen is the reference implementation of "everything from Phase 2, no more, no
less." The interesting Qwen-specific choices are at the *training* and *data* level:

- **Multilingual + code-heavy pretraining**: Qwen is notably strong on Chinese and on
  code-benchmarks because the pretraining mix is heavily weighted toward both.
- **YaRN long-context extension** (2.3): trained at 4k–32k, extended to 128k (1M experimentally in
  Qwen2.5) via RoPE-frequency interpolation + a small long-context fine-tune.
- **MoE in Qwen2.5-MoE** follows the DeepSeekMoE pattern (2.5): fine-grained routed experts +
  shared expert, top-k routing. This is the post-DeepSeek consensus MoE design.
- **Alignment**: Qwen uses a multi-stage SFT + RLHF + DPO (4.3) pipeline with emphasis on
  multilingual instruction following and tool use (Qwen-Agent).

## Architecture diff vs. Llama-2/3

| Aspect | Llama-2 | Llama-3 | **Qwen2 / 2.5** |
|---|---|---|---|
| Norm | RMSNorm, pre-LN | same | same |
| Activation | SwiGLU | SwiGLU | SwiGLU |
| PE | RoPE | RoPE | RoPE |
| Attention | GQA (70B) | GQA (all) | GQA (all) |
| Context (train) | 4k | 8k | 32k (Qwen2.5) |
| Context (extended) | — | YaRN → 128k (3.1) | YaRN → 128k–1M |
| MoE variant | — | — | Qwen2.5-MoE (shared+fine-grained) |
| Tokenizer | BPE (32k) | Tiktoken (128k) | Tiktoken-like (151k) |

The Qwen vs. Llama differences are mostly *data, tokenizer, and context*, not novel
architecture — which is itself the lesson: by 2024 the architectural stack had converged, and
differentiation moved to data, scale, and alignment.

---

## Qwen3 — unified thinking mode + thinking budget

> Source: abstract of [2505.09388](https://arxiv.org/abs/2505.09388) (read in full before
> writing).

### What it accomplished (per the abstract)

- The Qwen3 series spans "models of both dense and Mixture-of-Expert (MoE) architectures, with
  parameter scales ranging from 0.6 to 235 billion."
- The headline contribution: "the integration of **thinking mode** (for complex, multi-step
  reasoning) and **non-thinking mode** (for rapid, context-driven responses) into a unified
  framework." The abstract states this "eliminates the need to switch between different models —
  such as chat-optimized models (e.g. GPT-4o) and dedicated reasoning models (e.g. QwQ-32B) — and
  enables dynamic mode switching based on user queries or chat templates." One model serves both
  regimes; no separate reasoning model needed.
- A **"thinking budget mechanism"**: "allowing users to allocate computational resources
  adaptively during inference, thereby balancing latency and performance based on task
  complexity." So the user (or the model itself) can dial how much reasoning compute to spend
  per query.
- **Strong-small-model distillation**: "by leveraging the knowledge from the flagship models, we
  significantly reduce the computational resources required to build smaller-scale models, while
  ensuring their highly competitive performance." (This is the R1-distillation pattern, 4.4,
  applied at the family level.)
- **Multilingual expansion**: from 29 (Qwen2.5) to **119 languages and dialects**.
- All models released under Apache 2.0.

### How it works (per the abstract)

The architectural details are not given in the abstract (it does not specify attention variant,
MoE routing, etc.); the abstract's emphasis is on the *training/inference regime* rather than
the block-level architecture. What is stated:

- The thinking/non-thinking modes are "integrated... into a unified framework" and switched "based
  on user queries or chat templates" — i.e. mode selection is a prompt/template-level control,
  not a separate model. This is the same idea as Llama-Nemotron's reasoning toggle (3.4), but
  Qwen3 frames it as a *unified* design from the start rather than a post-hoc mode.
- The **thinking budget** is an inference-time compute allocation — directly addressing the
  efficiency-of-reasoning problem (cf. 4.4: long reasoning traces are expensive; not every query
  needs them).
- The "knowledge from flagship models" → smaller models pipeline is distillation (cf. R1-Distill,
  4.4), explicitly cited as how Qwen3 keeps small-model training cheap.

*(The abstract is silent on the exact attention/MoE internals of Qwen3; this module does not
speculate. The Qwen2 stack described earlier in this module is the reasonable prior; consult the
PDF for the Qwen3-specific architecture deltas.)*

### Where it sits in the curriculum

Qwen3 is Qwen's entry in the 2025 **"one model, two modes"** theme — the response to the
realization that maintaining separate chat models (fast) and reasoning models (slow, R1-style)
is wasteful. The same problem is addressed by:

- **Llama-Nemotron** (3.4): reasoning-mode toggle via system prompt.
- **GLM-4.5** (3.6): "hybrid reasoning method that supports both thinking and direct response
  modes" (per its abstract).
- **Qwen3** (here): unified thinking/non-thinking + thinking budget.

Three independent labs converging on "one model, switchable reasoning depth, controllable
budget" is strong evidence this is the 2025 default reasoning-serving pattern. Qwen3's
*thinking-budget mechanism* is the most explicit "make the cost controllable" formulation.

### Architecture diff (Qwen2 → Qwen3, per the abstracts)

| Aspect | Qwen2 / 2.5 | **Qwen3** |
|---|---|---|
| Modes | chat only (reasoning via separate QwQ-32B) | **unified thinking + non-thinking, switchable** |
| Inference compute control | none | **thinking budget mechanism** |
| Small-model creation | from-scratch training | **distillation from flagship** |
| Languages | 29 | **119** |
| Sizes | dense + MoE | dense + MoE, **0.6B–235B** |

## Why it mattered / legacy

- **The reference "default stack" model.** Qwen is the cleanest exemplar of
  RMSNorm+SwiGLU+RoPE+GQA(+MoE) — useful as a baseline when reading more exotic designs (DeepSeek,
  MiniMax, Nemotron-H).
- **Multilingual open frontier.** Qwen's Chinese (and broadly non-English) capability set a bar
  that pushed every open lab to take multilingual data seriously.
- **MoE + dense from one recipe.** Qwen2.5 ships both dense (0.5B–72B) and MoE (232B/A22B) from
  the same stack, confirming the Phase-2 thesis that MoE is "the FFN swapped for the 2.5 recipe"
  with everything else unchanged.

## Reproduction / verification notes

- Qwen-1/Qwen2/Qwen2.5 are **open weights**, so capabilities are directly verifiable. The
  architectural details in the technical reports match the released configs.
- The Qwen2.5 1M-context claim is *experimental*; the production long-context is 128k. Treat the
  1M number as "lab demo" until you test it on your own needle-in-haystack workload.

## Figures

- (No Qwen-specific diagram — it uses the standard block from
  [transformer-block-anatomy.svg](../../assets/svg/transformer-block-anatomy.svg) and the MoE
  diagram from [mixture-of-experts.svg](../../assets/svg/mixture-of-experts.svg).)

## Related in this repo

- The stack Qwen assembles: [Phase 2](../../02-architecture-innovations/) modules.
- The MoE recipe Qwen2.5 uses: [MoE (2.5)](../../02-architecture-innovations/05-mixture-of-experts/),
  [DeepSeek (3.1)](../02-deepseek/).
- The long-context extension: [RoPE/YaRN (2.3)](../../02-architecture-innovations/01-positional-encoding/).
