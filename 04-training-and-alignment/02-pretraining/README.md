# Pretraining — Tokenization, Data, and the Objective

> **Module 4.2** · Not a single paper, but the engineering decisions that determine whether a
> scaled model is actually good: *how you tokenize, what data you mix and in what order, and
> whether you augment the next-token objective* (MTP, already covered architecturally in 3.1).
> This module is the connective tissue between scaling laws (4.1) and the lab recipes in Phase 3.

No single canonical paper — this module synthesizes from the technical reports of Llama, Qwen,
DeepSeek, Chinchilla, and the tokenization/objective literature. Key references are cited inline.

---

## TL;DR

A base LLM is `next-token prediction on a curated token stream`. The three decisions that
separate a good base model from a wasteful one:

1. **Tokenization** — BPE / SentencePiece with a vocabulary sized ~32k–256k. Choice of tokenizer
   determines your effective data volume (compression ratio), multilingual fairness, and code
   handling. Most 2024 flagships converge on ~128k–151k vocab Tiktoken-style BPE.
2. **Data** — the single biggest determinant of base-model quality. Mixing web text, books, code,
   academic, and (increasingly) synthetic data; deduplication; quality filtering; and the
   *ordering* (curriculum) all matter. Chinchilla (4.1) showed you need ~20 tokens/param;
   Llama-3 (4.1) showed 200–1900 tokens/param of *good* data is even better.
3. **Objective augmentation** — plain CLM (1.3) is the default; **MTP** (3.1) adds multi-token
   lookahead for richer signal; (historically) span corruption (1.4) and MLM (1.2) are
   alternatives that lost. Most 2024+ flagships are CLM, optionally + MTP.

## 1. Tokenization

### BPE / SentencePiece — the standard

**Byte-Pair Encoding (BPE)**: start with bytes (or characters) as initial tokens; iteratively
merge the most frequent adjacent pair into a new token, until the vocabulary reaches target size
`V`. The result is a vocabulary where frequent sequences are single tokens and rare ones are
broken into subwords/bytes.

**SentencePiece** (Google, 2018): implements BPE (or "Unigram") directly on raw text, treating
whitespace as a normal character (so it works for languages without spaces, e.g. Chinese). The
de-facto standard for multilingual LLMs.

**Tiktoken** (OpenAI): a fast BPE implementation used by GPT-3.5/4 and adopted (in variant form)
by Llama-3, Qwen2, GLM-4. Pure BPE, byte-level.

### Why it matters

- **Compression ratio** determines *effective data volume*. A tokenizer that compresses English
  at 4 chars/token gives you 2× more "tokens" per byte than one at 2 chars/token — directly
  affecting your `D` in the scaling law (4.1) at fixed bytes.
- **Multilingual fairness**: if the tokenizer compresses English well but Chinese poorly, the
  Chinese data is "taxed" (more tokens per character → effectively less Chinese training per
  byte). This is why Chinese-strong models (Qwen, GLM) have large, Chinese-optimized vocabularies
  (Qwen2.5: 151k).
- **Code**: code has long identifiers and rare symbols; a tokenizer that splits every identifier
  into single chars wastes capacity. Code-aware tokenization (preserving common identifiers,
  whitespace handling) materially helps code benchmarks.
- **Vocabulary size tradeoff**: larger `V` → better compression but bigger embedding matrix
  (`V × d_model` params, non-trivial at `V=128k, d=12288`). 128k is the 2024 sweet spot; very
  large vocabs are mostly embedding-parameter overhead.

### The trend

| Era | Vocab size | Tokenizer | Notes |
|---|------|---|---|
| GPT-2 (2019) | 50k | BPE | byte-level |
| Llama-2 (2023) | 32k | SentencePiece BPE | |
| Llama-3 (2024) | 128k | Tiktoken BPE | 8× expansion for multilingual + code |
| Qwen2.5 (2024) | 151k | Tiktoken-like | Chinese-optimized |
| DeepSeek-V3 (2024) | 128k | BPE | |

The vocab growth from 32k → 128k+ between Llama-2 and Llama-3 is one of the bigger "boring but
important" pretraining shifts — it materially improved multilingual and code quality.

## 2. Data — the real determinant

### The components

A modern pretraining mix (illustrative, from Llama/Qwen/DeepSeek reports):

| Source | Typical share | Why |
|---|---|---|
| Web text (CommonCrawl, filtered) | 50–70% | breadth, volume |
| Code (GitHub, filtered) | 10–30% | reasoning, structure, tool use |
| Books / long-form | 5–15% | long-context, knowledge |
| Academic / scientific | 1–5% | technical knowledge |
| Multilingual (non-English) | 10–30% (varies) | language coverage |
| Synthetic (2024+) | growing | high-quality reasoning/math, esp. for later training |

### The pipeline (every lab does some version of this)

1. **Deduplication** (exact + fuzzy MinHash). Critical — duplicates inflate apparent data and
   hurt generalization. Many "scaling laws break" results trace back to un-deduped data.
2. **Quality filtering** — heuristic (language ID, length, perplexity-under-a-small-model,
   "is this coherent English"), and classifier-based (train a fast classifier on
   high/low-quality examples, filter by score).
3. **Safety / PII filtering** — remove obvious PII, toxic content, etc. (imperfect; this is
   where many base-model failures originate).
4. **Mixing & curriculum** — the *proportions* matter (code-heavy mixes → better code;
   multilingual-heavy → better multilingual), and often the *ordering* (start with more
   general/educational data, phase in web data, finish with high-quality long-form). Llama and
   DeepSeek both report staged curricula.
5. **Upsampling key sources** — e.g. Wikipedia, arXiv, high-quality code are often upsampled
   relative to their natural web frequency.

### The Chinchilla + overtraining implication (link to 4.1)

Chinchilla says ~20 tokens/param. But that assumes *each token is equally informative*. The
2024 reality: **data quality is the bottleneck, not data quantity.** Getting 15T *high-quality*
tokens (Llama-3) is much harder than getting 15T tokens of raw web; the filtering/dedup pipeline
is where most of the engineering goes. And once you have it, overtraining small models on it
(4.1) is the winning serve-cost strategy.

### Synthetic data (the 2024+ frontier)

As human-text data is exhausted (the "data wall" argument), labs increasingly generate synthetic
data — especially for **code, math, and reasoning** — using existing strong models, then filter
it heavily and mix it in. DeepSeek-V3, Qwen2.5-Math, and NVIDIA's Nemotron-4 pipeline (3.4) all
rely on substantial synthetic-data components. This is a return to the "self-improvement" idea,
made practical by stronger generator models + rigorous filtering. (The risks — model collapse,
generator-bias amplification — are active research; treat synthetic-data-heavy training as
"powerful but needs care.")

## 3. The objective

### CLM is the default

By 2022 the field converged on plain **causal language modeling** (1.3): predict the next token,
cross-entropy loss, done. The reasons (recap from 1.3):

- No train/inference mismatch (the objective *is* the deployment task).
- Infinite data (any text is automatically labeled).
- Scales cleanly.

### MTP as the augmentation (link to 3.1)

**Multi-Token Prediction** (DeepSeek-V3, GLM-4.5) augments CLM by predicting `D+1` tokens ahead
per position via cheap stacked heads. Benefits (recap from 3.1):

- `D+1`× supervision signal per trunk forward → better data efficiency.
- Forces planful representations (the trunk must encode enough to predict 2+ ahead).
- Provides a built-in speculative-decoding draft head at inference.

This is the one objective-augmentation that has actually shipped at flagship scale in 2024–2025.
Whether it becomes universal or stays a DeepSeek/GLM choice is TBD.

### What lost

- **MLM** (BERT, 1.2): train/inference mismatch; not generative. Survives only for encoder
  embedding models (NV-Embed, 3.4).
- **Span corruption** (T5, 1.4): the sentinel-target format is artificial; CLM is simpler and
  scales better. Survives in some translation / encoder-decoder niches.
- **Autoregressive blank filling** (GLM-original, 3.6): legitimate third option, but GLM itself
  abandoned it for CLM in the flagship — same lesson.

The pattern: *the simplest generative objective that matches deployment wins*, and augmentations
(MTP) are adopted only when they compose cleanly with CLM.

## Why it mattered / legacy

- **Data is the moat.** Architectures are increasingly public (Phase 2 + 3); the differentiator
  in 2024+ base-model quality is *the data pipeline*. This is why open labs (Llama, Qwen,
  DeepSeek) invest heavily in documented data curation, and why their reports read like data
  engineering papers.
- **The tokenizer is a quiet lever.** The 32k→128k vocab move and Chinese/code-aware
  tokenization are responsible for real, measurable quality gains that no architectural change
  would have produced.
- **Synthetic data is the next frontier.** Whether the "data wall" is real or not, the move to
  synthetic-augmented pretraining (especially for reasoning/math) is the most consequential
  pretraining shift of 2024–2025, and the one most likely to reshape the field in 2026+.

## Reproduction / verification notes

- Tokenizer compression ratios are directly measurable (encode a corpus, count tokens/byte) and
  reproduce trivially. The multilingual-fairness claim reproduces by comparing per-language
  tokens/char.
- Data-mix effects are well-documented in Llama/Qwen/DeepSeek reports but hard to *independently*
  verify (you'd need to retrain). Treat reported mixes as recipes, not universal optima —
  they're tuned to each lab's data pool.
- Synthetic-data contributions are often under-disclosed (labs don't publish exactly what they
  generated); treat "trained on N% synthetic" claims as approximate.

## Related in this repo

- The objective: [GPT / CLM (1.3)](../../01-foundations/04-gpt-family/), [BERT / MLM (1.2)](../../01-foundations/03-bert/),
  [T5 / span corruption (1.4)](../../01-foundations/05-t5/).
- The budget: [Scaling laws (4.1)](../01-scaling-laws/).
- MTP in context: [DeepSeek-V3 (3.1)](../../03-lab-architectures/02-deepseek/).
- Synthetic-data alignment: [NVIDIA Nemotron-4 (3.4)](../../03-lab-architectures/03-nvidia/).
