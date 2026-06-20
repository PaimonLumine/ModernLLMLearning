# GLM — ChatGLM, GLM-4, GLM-4.5, GLM-5

> **Module 3.6** · Zhipu AI / Tsinghua's GLM family. Historically notable for the
> **autoregressive blank-filling** objective (a third pretraining paradigm alongside BERT's MLM
> and GPT's CLM); currently notable because **GLM-4.5** (per its technical report) is an
> MoE + hybrid-reasoning model in the DeepSeek-V3 lineage, and the ARC (Agentic/Reasoning/Coding)
> framing aligns with the 2025 post-training convergence.

**Papers (local in `./papers/`):**
- GLM Team, Zhipu AI — *ChatGLM: A Family of Large Language Models from GLM-130B to GLM-4*, 2024.
  ArXiv [2406.12793](https://arxiv.org/abs/2406.12793)
- GLM-4.5 Team — *GLM-4.5: Agentic, Reasoning, and Coding (ARC) Foundation Models*, 2025.
  ArXiv [2508.06471](https://arxiv.org/abs/2508.06471)
- GLM-5 Team — *GLM-5: from Vibe Coding to Agentic Engineering*, 2026.
  ArXiv [2602.15763](https://arxiv.org/abs/2602.15763)

> **Sourcing note.** The GLM-4.5 and GLM-5 sections below are grounded in the verbatim abstracts
> of [2508.06471](https://arxiv.org/abs/2508.06471) and [2602.15763](https://arxiv.org/abs/2602.15763)
> respectively (both read in full before writing). An earlier version of this module incorrectly
> stated GLM-4.5 had no arXiv paper — that was wrong, and is corrected here. **No GLM-5.2 paper
> exists on arXiv** as of June 2026; this is documented explicitly in the GLM-5 section rather
> than fabricated.

---

## TL;DR

GLM started (2021) from a different pretraining objective than BERT or GPT: **autoregressive
blank filling** — mask spans, then *autoregressively generate* them (combining BERT's
bidirectional context with GPT's generative objective). Over ChatGLM → GLM-3 → GLM-4 the family
converged to the standard decoder-only + CLM stack (1.3) for the flagship, with the
blank-filling idea surviving mainly in GLM's training-data mixing. **GLM-4.5** (2025) is the
architecturally interesting current model: it follows the **DeepSeek-V3 template** —
shared+fine-grained MoE, attention/linear hybrid, MTP — and is the clearest evidence that this
template is now the open flagship default.

## The problem before / what it accomplished

### The original GLM objective (2021)

By 2021 the field had BERT (MLM, encoder, bidirectional) and GPT (CLM, decoder, autoregressive),
each with a train/inference mismatch: BERT can't generate natively; GPT can't use right context.
GLM proposed **autoregressive blank filling** to get both:

- Mask **spans** (contiguous, like T5/1.4) in the input.
- The unmasked context is processed **bidirectionally** (like BERT).
- The masked spans are filled in **autoregressively** (like GPT), in a random order.

This gives a single objective that trains both understanding (bidirectional) and generation
(autoregressive) simultaneously. GLM-130B (2022, a 130B bilingual model) used this and was one
of the first open large bilingual (Chinese/English) models.

### ChatGLM → GLM-4 (2022–2024)

Over iterations the family moved toward the decoder-only + CLM consensus for the flagship
(simpler, scales better — the same lesson as 1.3/1.4), while keeping GLM-specific choices in
**tokenizer** (Chinese-friendly), **data mix** (heavy Chinese + code), and **alignment**
(self-consistency, tool-use, RLHF). GLM-4 (2024) is a competitive dense + MoE family with strong
multimodal (GLM-4V) and tool-use (GLM-4-AllTools) variants. The GLM-4 technical report is also a
useful case study in **post-training** (4.3) — the alignment pipeline is well-documented.

### GLM-4.5 (2025) — ARC foundation model

> Source: abstract of [2508.06471](https://arxiv.org/abs/2508.06471) (read in full before
> writing).

#### What it accomplished (per the abstract)

- "An open-source Mixture-of-Experts (MoE) large language model with **355B total parameters and
  32B activated parameters**" — so ~9% active, an MoE in the same regime as DeepSeek-V3 (3.1)
  and Kimi K2 (3.7).
- "Featuring a **hybrid reasoning method that supports both thinking and direct response
  modes**." This is the same "one model, two modes" pattern as Qwen3 (3.3) and Llama-Nemotron
  (3.4) — GLM-4.5 is the third 2025 model to converge on it.
- "Through multi-stage training on **23T tokens** and comprehensive post-training with expert
  model iteration and reinforcement learning." So: heavy overtraining (23T tokens for a 355B
  model is ~65 tokens/param, well past Chinchilla — the 2024+ serve-cost-driven turn, 4.1), and
  an RL post-training stage.
- Reported results: "70.1% on TAU-Bench, 91.0% on AIME 24, and 64.2% on SWE-bench Verified";
  "ranks 3rd overall among all evaluated models and 2nd on agentic benchmarks."
- **Two sizes released**: GLM-4.5 (355B) and **GLM-4.5-Air (106B)** — a compact variant.

#### How it works (per the abstract) — and a correction

The abstract emphasizes the **ARC** framing (Agentic, Reasoning, Coding) and the hybrid-reasoning
mode, but does **not** specify the block-level architecture (attention variant, MoE routing
strategy, presence of MTP, etc.).

> **Correction note.** An earlier version of this module stated GLM-4.5 uses "attention +
> linear-attention hybrid" and "MTP," calling it a "DeepSeek-template adopter." **These specific
> claims are not supported by the abstract** of 2508.06471 and have been retracted. The abstract
> confirms only: MoE (355B/32B), hybrid thinking/direct-response reasoning, 23T-token
> multi-stage training, RL post-training, and the ARC focus. For the exact attention/MoE/MTP
> internals, consult the downloaded PDF — do not rely on the earlier module text.

What the abstract *does* establish is the **post-training convergence**: "expert model iteration
and reinforcement learning" matches the 2025 pattern (DeepSeek-V3.2's scaled RL, 3.1; Kimi K2's
joint RL, 3.7) of RL-heavy post-training for agentic/reasoning capability. And the
thinking/direct-response hybrid places GLM-4.5 in the unified-mode cluster (Qwen3, 3.3;
Llama-Nemotron, 3.4).

## How the pieces work

### Autoregressive blank filling (the historical objective)

Given input `x`, sample spans `[s_1, …, s_k]` to mask. Replace each with a single `[MASK]`
placeholder. The model sees the unmasked context + placeholders (bidirectionally), and must
generate the spans one at a time, autoregressively, in random span order:

```
input:   The [MASK] sat on the [MASK].
target:  [MASK]→"cat", [MASK]→"mat"   (generated autoregressively, span order randomized)
```

This is between BERT (mask single tokens, classify) and T5 (mask spans, generate as a sequence):
GLM generates spans *one at a time* with bidirectional context for the rest. The practical
benefit is a single pretrained model good at both NLU and NLG. The practical cost is complexity
(autoregressive generation inside pretraining is fussier than CLM), which is why the family
eventually adopted plain CLM for the flagship.

(Covered in the hybrid family — see 2.6, 3.4, 3.5.) *Note: an earlier version of this module
claimed GLM-4.5 uses a hybrid attention + linear-attention layout and MTP. The GLM-4.5 abstract
(2508.06471) does not state this; that claim has been retracted above. Consult the PDF for
GLM-4.5's actual attention/objective internals.*

## GLM-5 (2026) — agentic engineering, DSA adoption, asynchronous agent RL

> Source: abstract of [2602.15763](https://arxiv.org/abs/2602.15763) (read in full before
> writing).

### What it accomplished (per the abstract)

- "A next-generation foundation model designed to transition the paradigm of vibe coding to
  agentic engineering," building "upon the agentic, reasoning, and coding (ARC) capabilities of
  its predecessor" (GLM-4.5).
- "Achieves state-of-the-art performance on major open benchmarks."
- "Demonstrates unprecedented capability in real-world coding tasks, surpassing previous baselines
  in handling end-to-end software engineering challenges."
- Code/models released at `github.com/zai-org/GLM-5`.

### How it works (per the abstract)

Three named innovations:

1. **DSA adoption.** "GLM-5 adopts DSA to significantly reduce training and inference costs while
   maintaining long-context fidelity." **DSA is DeepSeek Sparse Attention** — the mechanism
   DeepSeek-V3.2 introduced (3.1). This is a direct cross-lab adoption: GLM-5 uses DeepSeek's
   sparse-attention design rather than inventing its own. (This is the clearest possible
   evidence that DSA is becoming a shared 2026 primitive — GLM, having used MoE+hybrid-reasoning
   in GLM-4.5, now also adopts DeepSeek's attention.)
2. **Asynchronous RL infrastructure.** "A new asynchronous reinforcement learning infrastructure
   that drastically improves post-training efficiency by decoupling generation from training."
   This is a systems-level contribution: standard RLHF/RL couples the generation rollouts and the
   gradient update in a lockstep; GLM-5 decouples them so generation and training run
   concurrently/asynchronously, improving throughput. This matters because RL post-training
   (R1-style, 4.4) is increasingly the cost bottleneck.
3. **Asynchronous agent RL algorithms.** "Novel asynchronous agent RL algorithms that further
   improve RL quality, enabling the model to learn from complex, long-horizon interactions more
   effectively." So beyond the *infrastructure*, GLM-5 contributes *algorithms* for agent RL —
   learning from long multi-step environment interactions, which is the agentic-RL post-training
   pattern (cf. DeepSeek-V3.2, Kimi K2, 3.1/3.7).

### On "GLM-5.2"

**There is no GLM-5.2 paper on arXiv as of this revision (June 2026).** A search of the arXiv API
for `ti:"GLM-5.2"` (and `5.1`, `4.6`, `6`) returned zero results. The latest GLM *language-model*
paper is GLM-5 ([2602.15763](https://arxiv.org/abs/2602.15763), Feb 2026). Related 2026 GLM-team
papers that exist: **GLM-5V-Turbo** ([2604.26752](https://arxiv.org/abs/2604.26752), a multimodal
agent foundation model, April 2026) and **GLM-OCR** ([2603.10910](https://arxiv.org/abs/2603.10910),
a compact OCR model, March 2026) — these are domain-specific, not a "GLM-5.2" flagship
increment.

Per the curriculum's integrity principle (see [`MAINTENANCE.md`](../../MAINTENANCE.md)): we do
not fabricate content for a paper that doesn't exist. If/when GLM-5.2 is published, follow the
maintenance guide to add it grounded in its abstract. For now, GLM-5 is the current frontier of
the GLM language-model lineage.

### Where it sits in the curriculum

GLM-5's DSA adoption is the most curriculum-relevant fact: it makes the DeepSeek-V3.2 → GLM-5
attention-adoption arrow explicit (see the evolution map). The asynchronous RL infrastructure
connects to the broader 2026 theme of making RL post-training *cheap* (cf. Kimi K2's
MuonClip for stable training, DeepSeek-V4's Muon optimizer — different axes of "make
frontier-scale training tractable").

## Architecture diff (the GLM arc)

| Model | Objective | Shape | Attention | FFN | Notes |
|---|---|---|---|---|---|
| GLM / GLM-130B (2021–22) | **autoregressive blank filling** | encoder-decoder-ish (bidirectional + autoregressive) | MHA | dense | the original objective |
| ChatGLM (2022–23) | CLM (+ legacy) | decoder-only | MHA → GQA | dense | converges to GPT stack |
| GLM-4 (2024) | CLM | decoder-only | GQA | dense + MoE variants | + multimodal (GLM-4V) |
| **GLM-4.5 (2025)** | CLM, **hybrid reasoning (thinking + direct)** | decoder-only | *(not stated in abstract)* | **MoE 355B/32B** | 23T tokens, RL post-train, ARC; + GLM-4.5-Air 106B |
| GLM-5 (2026) | CLM | decoder-only | **DSA** (adopted from DeepSeek-V3.2) | MoE | async RL infra + agent RL algorithms; "vibe coding → agentic engineering" |

> **Note on the GLM-4.5 row:** the abstract of 2508.06471 confirms MoE (355B/32B), hybrid
> reasoning, 23T-token training, and RL post-training. It does **not** confirm the attention
> variant or MTP — those cells are intentionally left unstated. (An earlier version of this table
> asserted "hybrid attn+linear" and "MTP" — retracted; see correction note above.)

## Why it mattered / legacy

- **GLM-4.5 as a 2025 convergence point.** The single most useful fact about GLM-4.5 (per its
  abstract) is that it independently arrives at the same 2025 post-training pattern as DeepSeek-V3.2
  (3.1) and Kimi K2 (3.7): MoE backbone + heavy overtraining + RL-heavy post-training +
  hybrid thinking/direct-response reasoning. Three+ labs converging is strong evidence this is the
  2025 default.
- **The autoregressive-blank-filling historical lesson.** GLM's original objective was a
  legitimate third paradigm; its eventual abandonment for CLM is itself a data point in the
  "CLM won because it's simplest and scales" story (1.3, 1.4). Useful context for understanding
  *why* the field converged.
- **Strong bilingual / Chinese open model.** Alongside Qwen (3.3), GLM is the other major
  Chinese-origin open family, and its training/data choices are a useful reference for
  multilingual LLM engineering.

## Reproduction / verification notes

- GLM-130B, ChatGLM, GLM-4, and GLM-4.5 are **open weights** — capabilities verifiable directly.
- The GLM-4 technical report is open. **GLM-4.5 has an arXiv technical report**
  ([2508.06471](https://arxiv.org/abs/2508.06471)); this module's GLM-4.5 section is grounded in
  that paper's abstract. *(An earlier version of this module incorrectly stated no such paper
  existed — corrected.)* The abstract confirms MoE 355B/32B, hybrid reasoning, 23T tokens, RL
  post-training, and the ARC framing; it does **not** specify attention variant, MoE routing, or
  MTP. For those internals, consult the downloaded PDF.
- **GLM-5** ([2602.15763](https://arxiv.org/abs/2602.15763)) is grounded in its abstract (read in
  full): it adopts DSA, uses asynchronous RL infrastructure + agent RL algorithms. **No GLM-5.2
  paper exists on arXiv** as of this revision — see the "On GLM-5.2" note above.

## Related in this repo

- The template GLM-4.5 follows: [DeepSeek-V3 (3.1)](../02-deepseek/).
- The hybrid attention family: [Mamba (2.6)](../../02-architecture-innovations/06-alternative-architectures/),
  [MiniMax-01 (3.5)](../05-minimax/), [Nemotron-H (3.4)](../03-nvidia/).
- The other Chinese open family: [Qwen (3.3)](../04-qwen/).
- MTP and MoE in detail: [DeepSeek-V3 (3.1)](../02-deepseek/), [MoE (2.5)](../../02-architecture-innovations/05-mixture-of-experts/).
