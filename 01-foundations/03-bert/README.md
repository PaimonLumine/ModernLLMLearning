# BERT — Devlin et al. (2018)

> **Module 1.2** · Establishes the **encoder-only / bidirectional / MLM** branch and the
> pretrain-then-finetune paradigm. Read this to understand (a) what was tried instead of GPT and
> (b) why the encoder-only shape still matters for embeddings/reranking.

**Paper:** Devlin, Chang, Lee, Toutanova — *BERT: Pre-training of Deep Bidirectional Transformers
for Language Understanding*, NAACL 2019.
**ArXiv:** [1810.04805](https://arxiv.org/abs/1810.04805)
**Local:** [`papers/devlin2018-bert.pdf`](./papers/devlin2018-bert.pdf)

See the comparison diagram: [`pretraining-paradigms.svg`](../../assets/svg/pretraining-paradigms.svg)

---

## TL;DR

BERT took the Transformer **encoder** (no causal mask — every token attends to every token),
invented the **Masked Language Model (MLM)** objective to make pretraining compatible with
bidirectionality, added a **Next Sentence Prediction (NSP)** auxiliary, and showed that a single
pretrained model fine-tuned with one extra layer beats task-specific architectures on 11 NLP
benchmarks at once. It defined the "pretrain once, fine-tune cheaply" workflow that dominated NLP
until GPT-3's in-context learning displaced it.

## The problem before

Pre-2018 NLP transfer learning was a mess: ELMo gave frozen contextual embeddings you stitched
into task architectures; ULMFiT fine-tuned an LSTM LM downstream but was still RNN-based. There
was no single pretrained backbone you could plug any task into. Meanwhile the Transformer (1.1)
had just landed, but only for translation.

The specific obstacle to using it for general pretraining: the encoder is bidirectional, but
standard "predict next token" (CLM) only works causally — predicting token `t` after seeing `t`
itself is trivial. **MLM is BERT's answer.**

## What it accomplished

- 11 GLUE tasks, SQuAD v1.1/v2.0, SWAG — SOTA on all of them with the *same* base model, just
  swapping the output head. This was unprecedented (every prior SOTA was task-specific).
- Made "fine-tune a pretrained Transformer" the default NLP workflow for 4+ years.
- **BERT-base** (110M, 12L, d=768) and **BERT-large** (340M, 24L, d=1024) became the reference
  sizes that everything was measured against.

## How it works

### Masked Language Modeling (MLM)

Mask 15% of tokens. Of those: 80% replaced with `[MASK]`, 10% with a random token, 10% left alone.
Train cross-entropy only on the masked positions.

```
input:   the  cat  [MASK]  on  the  mat          (original: "sat")
target:  sat   (at the masked position only)
```

The 80/10/10 split isn't random: pure `[MASK]` creates a train/test mismatch (no `[MASK]` at
inference); the 10% random + 10% keep force the model to keep a distributional representation for
every token.

### Next Sentence Prediction (NSP)

Binary head: given sentence A and B, is B the actual next sentence or a random one? Designed to
help tasks like NLI that need sentence-pair reasoning. **Later ablations (RoBERTa, 2019) showed
NSP is useless and removing it helps** — a useful cautionary tale about auxiliary objectives.

### Why bidirectional matters

A causal LM (GPT) at position `t` can't look right. For *understanding* tasks (classify a
sentence, extract an answer span) the right context is informative. BERT's encoder sees the whole
sequence, so its `[CLS]` token (a learned "summary" position) accumulates genuinely bidirectional
context — better representations for classification, at the cost of not being natively generative.

## Architecture diff vs. Transformer (1.1)

| Aspect | Transformer encoder (2017) | **BERT (2018)** |
|---|---|---|
| Objective | none defined (was a component) | **MLM + NSP** |
| Pretraining corpus | WMT translation pairs | **BooksCorpus + English Wikipedia** (~3.3B words) |
| Tokenization | BPE / wordpiece ad hoc | **WordPiece**, 30k vocab |
| Position embedding | sinusoidal (fixed) | **learned absolute** (max 512) |
| Fine-tuning protocol | task-specific heads, from scratch | **same backbone + one linear head per task** |

## Why it mattered / legacy

- **The pretrain→finetune paradigm** — even though GPT-3's in-context learning later reduced the
  need for per-task fine-tuning, the *idea* that you pretrain a general backbone and adapt it is
  the entire premise of modern LLM engineering.
- **The encoder-only shape survives** in 2024–2026 for **embedding and reranking models** —
  NV-Embed (3.4) is a bidirectional encoder fine-tuned for retrieval, and most "text embedding"
  APIs (bge, gte, e5) are encoder-style transformers. The bidirectional context genuinely helps
  for *representing* a passage even if it hurts for *generating* one.
- **MLM's lesson**: matching the pretraining objective to the model's *architectural inductive
  bias* matters. Causal models get CLM; bidirectional models need a denoising-style objective.

## What BERT did *not* become

The flagship LLM. By 2020 it was clear that (a) generative ability is too useful to give up,
(b) the train/inference mismatch of MLM is a real cost, and (c) decoder-only + CLM scales better.
BERT's branch became the *embeddings* branch; GPT's branch became the *LLM* branch. Both still
exist; only one of them runs your chatbot.

## Reproduction notes

GLUE/SQuAD numbers reproduce cleanly from the official code. The NSP-uselessness finding
(RoBERTa, [1907.11692](https://arxiv.org/abs/1907.11692)) is also reproduced across many
follow-ups — treat NSP as a historical artifact, not a recommendation.

## Figures

- [`pretraining-paradigms.svg`](../../assets/svg/pretraining-paradigms.svg) — BERT vs GPT vs T5
  objectives side-by-side.

## Related in this repo

- Why the decoder branch won: [GPT family (1.3)](../04-gpt-family/).
- The encoder-only shape's modern life: [NV-Embed (3.4)](../../03-lab-architectures/03-nvidia/).
