# The GPT Family — Radford (2018), Brown et al. (2020)

> **Module 1.3 ⭐** · Establishes the **decoder-only / autoregressive / next-token** branch that
> *every* modern LLM descends from. GPT-3's "in-context learning" is the conceptual break that
> made scale matter more than fine-tuning.

**Papers:**
- Radford, Narasimhan, Salimans, Sutskever — *Improving Language Understanding by Generative
  Pre-Training*, 2018 (GPT-1, never arXiv'd, OpenAI tech report).
  Local: [`papers/radford2018-gpt1-improving-language-understanding-by-generative-pretraining.pdf`](./papers/radford2018-gpt1-improving-language-understanding-by-generative-pretraining.pdf)
- Brown, Mann, Ryder, Subbiah, Kaplan, … — *Language Models are Few-Shot Learners*, NeurIPS 2020.
  ArXiv: [2005.14165](https://arxiv.org/abs/2005.14165)
  Local: [`papers/brown2020-gpt3-language-models-are-few-shot-learners.pdf`](./papers/brown2020-gpt3-language-models-are-few-shot-learners.pdf)

See the comparison diagram: [`pretraining-paradigms.svg`](../../assets/svg/pretraining-paradigms.svg)

---

## TL;DR

GPT-1 took the Transformer **decoder** (the half BERT threw away), pretrained it with a plain
**next-token / causal LM** objective on unlabeled text, and fine-tuned it for downstream tasks —
mirroring BERT but on the generative side. GPT-3 (175B) then showed that at sufficient scale the
*fine-tuning step disappears*: you just describe the task in the prompt with a few examples
("few-shot in-context learning") and the model does it. This reframed LLMs from "pretrained
backbone you adapt" into "general-purpose engine you prompt" — the frame every lab in Phase 3
builds for.

## The problem before

- BERT (1.2) had nailed the *understanding* side but its MLM objective made it a poor *generator*.
- Generative pretraining existed (ULMFiT) but on LSTMs.
- The question: can a **decoder-only Transformer** trained with the trivially simple "predict next
  token" objective be a competitive general-purpose model? (GPT-1: yes, on par with BERT for many
  tasks.) And: does that approach *scale* in a way MLM doesn't? (GPT-3: spectacularly.)

## What it accomplished

### GPT-1 (2018)
- Decoder-only Transformer, 12 layers, d=768, 117M params.
- Pretrained on BooksCorpus (~7000 unique books) with CLM, then fine-tuned per task with
  task-specific heads (classification, entailment, similarity, multiple-choice).
- Beat BERT on 9/12 tasks studied despite using only ~1/4 the pretraining data — strong evidence
  that the decoder shape + generative objective was viable.

### GPT-3 (2020)
- 175B params (96 layers, d=12288, 88 heads), trained on ~300B tokens of filtered CommonCrawl +
  webtext + books.
- The headline result: **few-shot / one-shot / zero-shot in-context learning**. With no parameter
  updates, just `k` examples in the context, GPT-3 does translation, Q&A, arithmetic,
  code-completion, novel-word-in-sentence, etc., often matching fine-tuned BERT-large models.
- Showed **smooth scaling of capability with model size** on most tasks — the empirical anchor for
  the entire scaling-laws program (4.1).

## How it works

### The objective — deceptively simple

$$\mathcal{L} = -\sum_t \log p(x_t \mid x_{<t}; \theta)$$

That's it. No masking tricks, no span corruption, no auxiliary heads. The same loss is used at
pretraining and at inference, so there is **no train/inference mismatch** (BERT's MLM had one).
The only architectural choice beyond the original Transformer is: drop the encoder and
cross-attention, keep the masked-self-attention decoder.

### Why this objective scales

1. **Infinite data**: any text is automatically a labeled example (every token is a label for the
  preceding context). You never run out.
2. **Objective = deployment**: a model trained to predict the next token is, by construction, a
  model that can *continue* any prompt — which is exactly what users want. BERT could not be
  prompted.
3. **Compression = understanding**: a model that predicts the next token well must, internally,
  model syntax, semantics, world knowledge, reasoning — anything that helps prediction. This is
  the (now-validated) bet behind "predict next token → general intelligence."
4. **Emergent behaviors at scale**: the same architecture that at 117M is "decent at fine-tuned
  classification" at 175B *few-shot-translates* and *writes code*. The behavior wasn't engineered;
  it emerged from scale. (Wei et al. 2022 would later formalize this as "emergent abilities.")

### In-context learning (GPT-3's key conceptual contribution)

Given a prompt of the form:

```
Translate English to French:
cheese → fromage
sea → mer
rocket →
```

GPT-3 completes `fusée` with no gradient steps. The model is doing **meta-learning via
attention**: the examples in the context configure the model's behavior. Three regimes:

| Regime | Prompt contains | Update? |
|---|---|---|
| Zero-shot | task description only | none |
| One-shot | 1 example | none |
| Few-shot | k examples (k ~ 10–100) | none |

This is what made "prompt engineering" a discipline and what made a single deployed model able to
serve thousands of tasks. It is also why alignment (4.3) became necessary — the model will
literally complete *any* prompt, including harmful ones.

## Architecture diff

### GPT-1 vs. Transformer (1.1)

| Aspect | Transformer (2017) | **GPT-1 (2018)** |
|---|---|---|
| Shape | encoder + decoder + cross-attn | **decoder-only** (encoder & cross-attn deleted) |
| Objective | seq2seq translation | **next-token CLM** |
| PE | sinusoidal | **learned absolute** |
| Norm | post-LN | **post-LN** (GPT-2 would move to pre-LN) |
| Fine-tuning | n/a | per-task heads on top |

### GPT-3 vs. GPT-1 (what scale changed)

Nothing architectural. GPT-3 is "GPT-1, but 1500× the params and 400× the data, with
alternating dense/sparse attention (for long context) and a learned final LayerNorm." The point of
GPT-3 is precisely that *the architecture didn't change* — only the scale did, and capability
emerged. This is the strongest possible evidence for the scaling-laws thesis (4.1).

## Why it mattered / legacy

- **The decoder-only + CLM recipe is the default.** Every Phase-3 model (Llama, Qwen, DeepSeek,
  GLM, Gemini dense, MiniMax's softmax-attention layers, …) uses *exactly* this shape and
  objective. The only thing they change is which Phase-2 components go inside the block.
- **In-context learning reframed the product.** Fine-tuning per task was the 2018–2020 world;
  prompting a single general model is the 2021+ world. This is why alignment (4.3) — making the
  model behave well *under arbitrary prompts* — became a first-class research area.
- **The scaling bet.** GPT-3 is the existence proof that motivated Kaplan (4.1) and Chinchilla
  (3.2 / 4.1). Without GPT-3, nobody would have believed "just train it bigger" works.

## What GPT did *not* solve

- **Alignment**: base GPT-3 happily completes "The top 10 ways to ___" with anything. This gap is
  what InstructGPT/RLHF (4.3) was built to close.
- **Reasoning**: GPT-3's few-shot arithmetic is patchy. Closing this gap is what Chain-of-Thought
  (4.4) and DeepSeek-R1 (3.1 / 4.4) address.
- **Long context**: GPT-3's 2k context is tiny by 2025 standards. Extending it is the RoPE/YaRN
  story (2.3).

## Reproduction notes

- GPT-1 is reproducible from the paper (and many open re-implementations exist).
- GPT-3 has **never been open-sourced**; its capabilities are reported, not independently
  verified at scale. Treat its headline numbers as *claims by the authors*, in contrast to e.g.
  Chinchilla/Llama where the recipe is fully public.
- The "emergent abilities" framing has since been contested (some abilities are smooth under
  better metrics); the *practical* point — bigger models do qualitatively new things — still holds.

## Figures

- [`pretraining-paradigms.svg`](../../assets/svg/pretraining-paradigms.svg) — GPT's CLM vs BERT's
  MLM vs T5's span corruption.

## Related in this repo

- The substrate GPT-1 modified: [Attention Is All You Need (1.1)](../01-attention-is-all-you-need/).
- Why fine-tuning was eventually replaced by RLHF: [Alignment (4.3)](../../04-training-and-alignment/03-alignment/).
- The scaling story GPT-3 motivated: [Scaling laws (4.1)](../../04-training-and-alignment/01-scaling-laws/).
