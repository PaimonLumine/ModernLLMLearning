# Qwen — Qwen, Qwen2, Qwen2.5, Qwen3, Qwen4 (dense + MoE)

> **Module 3.3** · Alibaba's Qwen family. Qwen3's contribution is a **unified thinking/non-thinking
> mode** (one model serves both chat and reasoning) plus a **thinking-budget mechanism** — a
> clean answer to the "do I emit a long reasoning trace or answer directly?" question that
> Llama-Nemotron (3.4) and GLM-4.5 (3.6) also tackle. **Qwen4** (Dec 2026) finally gives Qwen a
> genuinely non-standard architecture: a **hybrid of Gated DeltaNet (linear attention) and Qwen
> Sparse Attention**, 256-expert MoE, **n-gram embeddings**, and native 1M context — still at a
> 3B active-parameter budget.

**Papers (local in `./papers/`):**
- Bai, Jin, Shi, … — *Qwen Technical Report*, 2023. ArXiv
  [2309.16609](https://arxiv.org/abs/2309.16609)
- Yang, An, Pan, … — *Qwen2 Technical Report*, 2024. ArXiv
  [2407.10671](https://arxiv.org/abs/2407.10671)
- Yang et al. — *Qwen3 Technical Report*, 2025. ArXiv
  [2505.09388](https://arxiv.org/abs/2505.09388)
- Qwen Team — *Qwen4-35B-A3B* model card, Dec 2026.
  [huggingface.co/Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)
  *(No Qwen4 technical report is linked from the model card; the card is the primary source.
  Qwen4 claims are therefore **lab-reported, not paper-verified**.)*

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

---

## Qwen4 — hybrid linear + sparse attention, n-gram embeddings, native 1M

> **Source.** The [Qwen4-35B-A3B model card](https://huggingface.co/Qwen/Qwen4-35B-A3B)
> (created 3 Dec 2026; Apache-2.0), read in full. No Qwen4 technical report is linked from the
> card. Per the curriculum's sourcing rule, Qwen4 claims are marked **lab-reported, not
> paper-verified**. The card's benchmark *figure* is not transcribed here; do not treat numbers
> from secondary summaries as paper-verified.

### What it is

Qwen4-35B-A3B is an **image-text-to-text** model: a causal LM with a vision encoder, released as
a post-trained checkpoint. The card's parameter accounting is:

- **35B** language-model parameters, **3B activated** per token;
- **+20B** n-gram embedding parameters;
- **+2B** MTP parameters;
- **~56.8B** total safetensors parameters (the card's "57B" headline is the rounded total).

The headline architectural change is that Qwen4 is **no longer the plain "Phase-2 default"
stack** that earlier Qwen generations exemplified. It is a **hybrid of linear attention and
sparse attention**, with a 1,048,576-token native context.

### The layer layout

The card specifies **40 layers** with hidden dimension **2,048**:

```
10 × ( 3 × (Gated DeltaNet → MoE) → 1 × (Qwen Sparse Attention → MoE) )
```

So the stack alternates **30 Gated DeltaNet layers** (linear attention) with **10 Qwen Sparse
Attention layers** (sparse softmax attention), and every attention layer is followed by an MoE
FFN. This is the same "mostly cheap attention + periodic exact/sparse attention" template seen in
MiniMax-01, Nemotron-H, and Kimi Linear — but Qwen4's cheap layer is **Gated DeltaNet**, and its
exact layer is **sparse** rather than dense softmax.

### Gated DeltaNet (the linear layers)

Per the card:

- **32 linear-attention heads for V**, **16 for QK**;
- head dimension **128**.

Gated DeltaNet is a gated linear-attention / delta-rule family: it maintains a recurrent state
instead of a growing KV cache, so decode memory is fixed and long-sequence compute is linear.
The curriculum's linear-attention background is in [2.6](../../02-architecture-innovations/06-alternative-architectures/)
and [3.5](../05-minimax/); the card gives only the head configuration, not the full recurrence.

### Qwen Sparse Attention (the sparse layers)

Per the card:

- **16 query heads**, **2 KV heads** (GQA-style), head dimension **256**;
- **RoPE dimension 64**;
- **Indexer:** MQA with **4 query heads and 1 shared key head**, indexer head dimension **128**;
- **Budget: 512 blocks or 2,048 tokens**.

So each sparse layer selects a bounded set of KV blocks (2,048 tokens) via a lightweight indexer,
then performs exact attention over the selected tokens — the same two-level "index, then attend"
pattern as MiniMax's MSA/MSA2 and DeepSeek's DSA/CSA. The card does not specify the block size
explicitly; it gives the budget in both blocks (512) and tokens (2,048), which implies 4-token
blocks if both numbers refer to the same selection. *This module does not assert that inference;
the card is silent on the block-size definition.*

### MoE and the rest of the block

- **256 experts**, **8 routed + 1 shared** activated per token, expert intermediate dimension
  **512**. This is the DeepSeekMoE-style fine-grained + shared-expert recipe (2.5), now at a much
  larger expert count and a very small active budget.
- **Gated residual:** **4 branches**, bottleneck rank **256**. The card names the mechanism but
  does not give its full equations; treat it as a learned multi-branch residual mixing scheme.
- **MTP:** **1 layer**, "trained with multi-steps" — the same multi-token-prediction idea as
  DeepSeek-V3 (3.1), usable as a speculative-decoding draft path.
- **N-gram embedding:** **10,000,000** bigrams/trigrams injected **at layer 2**, costing **20B**
  parameters. The card's claim is that this "improves model quality without extra compute or
  accelerator memory overhead" — a lookup-style parameter expansion whose FLOPs are not on the
  dense compute path. The card does not detail the lookup/gating mechanism.

### Thinking control and token efficiency

The card exposes a **`reasoning_effort`** control with four levels:

| Level | Intended use (per card) |
|---|---|
| `xhigh` | complex tasks where quality matters most |
| `high` | common tasks (**default**) |
| `low` | fast responses with minimal thinking |
| `off` | disables thinking entirely |

`enable_thinking=False` is equivalent to `reasoning_effort="off"`; `preserve_thinking` is on by
default. The card notes the model "may judge a task simple enough to answer directly without
thinking, even at non-`off` reasoning effort levels" — i.e. effort is a ceiling, not a mandate.

The card's stated improvements are:

- **Long-horizon agentic capability** — deeper work on knowledge-work workflows, coding for
  visual/creative deliverables (frontend, 3D modeling, game development).
- **Token efficiency** — fewer interaction rounds, and "thinking is markedly more concise across
  all effort levels, with the levels now clearly better separated."

These are **lab-reported**; the card's benchmark figure is the evidence, and it is an image, not
a table of attributable numbers in the text.

### Architecture diff (Qwen3 → Qwen4)

| Aspect | **Qwen3 (2025)** | **Qwen4-35B-A3B (2026)** |
|---|---|---|
| Attention | standard GQA stack (per Qwen2 prior) | **hybrid: 30 Gated DeltaNet (linear) + 10 Qwen Sparse Attention** |
| Attention budget | dense softmax | **2,048 selected tokens / 512 blocks per sparse layer** |
| MoE | dense + MoE variants | **256 experts, 8 routed + 1 shared**, expert dim 512 |
| Extra parameters | — | **20B n-gram embedding + 2B MTP** |
| Residual | standard | **gated residual, 4 branches, rank 256** |
| Context | 32k train / extended | **1,048,576 native** |
| Reasoning control | thinking / non-thinking + budget | **`reasoning_effort`: xhigh / high / low / off** |
| Modality | text | **image-text-to-text (vision encoder)** |

### Where it sits in the curriculum

Qwen4 is significant because **the lab that was the "consensus-stack reference" now ships a
non-consensus architecture**. The 2026 convergence it joins:

- **Hybrid cheap + sparse attention for 1M context** — Qwen4 (Gated DeltaNet + Qwen Sparse
  Attention), MiniMax-M4 (MSA2), DeepSeek-V4.1-Flash (CED + CSA2), Kimi Linear (KDA + MLA).
- **Fine-grained MoE with a tiny active budget** — Qwen4 activates 3B of 35B LM parameters
  (plus a 20B lookup table that is not dense compute).
- **Explicit reasoning-effort control** — Qwen4's `xhigh/high/low/off` is the 2026 successor to
  Qwen3's thinking budget, and parallels MiniMax-M4's five effort levels and DeepSeek's
  controllable reasoning effort.

The interesting architectural bet is the **n-gram embedding**: instead of spending more dense
FLOPs, Qwen4 adds a large, sparsely accessed parameter table. That is conceptually adjacent to
DeepSeek-V4.1-Flash's **Engram** ("sparsely accessed conditional memory") — two labs, same 2026
question: *can we add knowledge capacity without adding per-token compute?*

### Reproduction / verification notes

- **Model card only.** There is no Qwen4 arXiv paper linked from the card; the card cites a
  Qwen3.8-Next architecture report (Aug 2026) and the Qwen4 model itself. All architecture
  numbers above are transcribed from the card.
- **Open weights, Apache-2.0**, so the architecture is directly inspectable in the config and
  weights. The *capability* claims and benchmark figure are **lab-reported**.
- The parameter accounting is easy to misread: "35B with 3B activated" refers to the **LM**, not
  the whole checkpoint. The card separately lists 20B n-gram and 2B MTP parameters, and the
  safetensors total is ~56.8B. When comparing Qwen4 to other "35B" models, compare the LM size and
  active count, and note the extra lookup table.
- The card gives a 2,048-token sparse budget but not the block-size definition; this module
  flags that gap rather than inferring it.

## Why it mattered / legacy

- **The reference "default stack" model.** Qwen is the cleanest exemplar of
  RMSNorm+SwiGLU+RoPE+GQA(+MoE) — useful as a baseline when reading more exotic designs (DeepSeek,
  MiniMax, Nemotron-H).
- **Multilingual open frontier.** Qwen's Chinese (and broadly non-English) capability set a bar
  that pushed every open lab to take multilingual data seriously.
- **MoE + dense from one recipe.** Qwen2.5 ships both dense (0.5B–72B) and MoE (232B/A22B) from
  the same stack, confirming the Phase-2 thesis that MoE is "the FFN swapped for the 2.5 recipe"
  with everything else unchanged.
- **The reference stack eventually diverged.** Qwen4 (2026) is the first Qwen flagship that is
  *not* the consensus Phase-2 stack: a linear + sparse hybrid, 256 experts, and a 20B n-gram
  lookup table. That a conservative lab made this jump is itself evidence that the 2026
  long-context/efficiency pressure is strong enough to overcome architectural inertia.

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
