# T5 — Raffel et al. (2019)

> **Module 1.4** · The **encoder–decoder / text-to-text** framing. Worth reading because (a) it's
> the cleanest statement of "one model, one objective, all tasks" and (b) some MoE and
> Google-internal designs still use the encoder-decoder shape.

**Paper:** Raffel, Shazeer, Roberts, Lee, Narang, Matena, Zhou, Li, Liu — *Exploring the Limits of
Transfer Learning with a Unified Text-to-Text Transformer*, JMLR 2020.
**ArXiv:** [1910.10683](https://arxiv.org/abs/1910.10683)
**Local:** [`papers/raffel2019-t5-exploring-the-limits-of-transfer-learning.pdf`](./papers/raffel2019-t5-exploring-the-limits-of-transfer-learning.pdf)

See the comparison diagram: [`pretraining-paradigms.svg`](../../assets/svg/pretraining-paradigms.svg)

---

## TL;DR

T5 reframes **every** NLP task — translation, summarization, classification, Q&A, regression — as
"text in, text out," prefixing the input with a task tag (e.g. `translate English to German:`).
The model is a standard Transformer encoder–decoder (kept from 1.1) pretrained with **span
corruption** (mask contiguous spans, generate them as a target sequence). It matched or beat
BERT/GPT/BART on most benchmarks and is the most thorough empirical study of pretraining design
choices ever published — Section 3 of the paper is a cookbook.

## The problem before

By 2019 there were three pretraining recipes (BERT's MLM, GPT's CLM, BART's denoising), three
shapes (encoder-only, decoder-only, encoder-decoder), and no clean story for which to use when.
Each task also had its own output head and loss. T5's contribution was as much **conceptual
unification** as it was modeling: declare that *every* task is string→string, and one model +
one loss handles all of them.

## What it accomplished

- One model, one loss, one inference procedure, SOTA on GLUE, SuperGLUE, CNN/DM summarization,
  SQuAD, WMT En→De/Fr/En — *simultaneously*.
- A **massive ablation study** (the bulk of the paper) sweeping objectives, architectures,
  tokenization strategies, datasets, and sizes. This is the reference "what should I pretrain on"
  cookbook for years.
- **T5-11B** was the largest encoder-decoder model of its era and a baseline everything was
  measured against until GPT-3.

## How it works

### Span corruption objective

Like BERT's MLM, but instead of predicting individual masked tokens, mask **contiguous spans** and
emit them as a *sequence* (so the decoder learns to generate, not just classify):

```
input  (encoder):  Thank you 〈X〉 me to your party 〈Y〉 week
target (decoder):  〈X〉 inviting 〈Y〉 last
```

15% of tokens corrupted; corrupted tokens grouped into spans of mean length 3; each span replaced
by a single sentinel token `〈X〉, 〈Y〉, …`. The decoder produces the sentinels interleaved with the
original tokens.

Why spans and not single tokens? Generating variable-length output is closer to downstream
generation tasks, and packing the target compactly makes the decoder efficient. Why sentinels?
They give the decoder a clean "where does each span go" signal.

### Text-to-text task framing

Every task is a string→string problem, disambiguated by a text prefix:

| Task | Input | Output |
|---|---|---|
| Translation | `translate English to German: That is good.` | `Das ist gut.` |
| Summarization | `summarize: [article text]` | `[summary]` |
| Classification | `cola sentence: The coin is easy to bite.` | `acceptable` |
| Regression | `stsb sentence1: … sentence2: …` | `3.8` (as text) |
| Q&A | `question: … context: …` | `[answer span]` |

This is the **same idea GPT-3 would later use for in-context learning** — task specification is
textual, not architectural. T5 needed the prefix; GPT-3 needed the prefix *and* examples. The
conceptual lineage is direct.

## Architecture diff vs. Transformer (1.1)

| Aspect | Transformer (2017) | **T5 (2019)** |
|---|---|---|
| Objective | seq2seq translation | **span corruption** (a denoising objective) |
| Task handling | one model per task | **text prefix + string I/O for all tasks** |
| PE | sinusoidal | **relative position bias** (bucketed) — a precursor to RoPE ideas |
| Tokenization | wordpiece ad hoc | **SentencePiece**, 32k unigram BPE |
| Scale | 65M / 213M | up to **11B** |

T5's **relative position bias** (added to the attention scores, learned per bucket of relative
distance) is worth noting: it's the encoder-decoder world's answer to "sinusoidal PE is too
rigid," and is conceptually adjacent to ALiBi (2.3) and RoPE (2.3) — all three encode *relative*
position rather than absolute.

## Why it mattered / legacy

- **The text-to-text / "instruction prefix" idea** directly anticipated instruction tuning (4.3)
  and is the spiritual ancestor of every modern chat model's system prompt + user message format.
- **The ablation cookbook** (objective choice, span length, vocab size, dataset) became the
  reference for pretraining design. Many of its conclusions ("span corruption with 15% masking and
  mean span 3 is a good default") were cargo-culted for years.
- **The encoder-decoder shape survives** in some places: GLM-4.5 (3.6) and some Google models keep
  encoder-decoder or partial variants; translation systems still use it. But for general LLMs the
  decoder-only shape (1.3) won on simplicity and scale efficiency.

## What T5 did *not* become

The flagship LLM shape. By ~2022 it was clear that decoder-only + CLM (1.3) is simpler, has no
train/inference objective mismatch (CLM is generative; span corruption's sentinel-target format is
slightly artificial), and scales better per parameter because there's no duplicated encoder/decoder
parameters. T5's *ideas* (text-to-text, relative position, span denoising) lived on; its *shape*
mostly didn't.

## Reproduction notes

The full T5 recipe is open (`t5x`, `transformers`). All benchmark numbers reproduce. The
ablations are the valuable part — read §3 of the paper as a standalone design guide.

## Figures

- [`pretraining-paradigms.svg`](../../assets/svg/pretraining-paradigms.svg) — T5's span corruption
  vs BERT's MLM vs GPT's CLM.

## Related in this repo

- The shape T5 kept: [Attention Is All You Need (1.1)](../01-attention-is-all-you-need/).
- The shape that displaced T5: [GPT family (1.3)](../04-gpt-family/).
- T5's relative position bias → [positional encoding (2.3)](../../02-architecture-innovations/01-positional-encoding/).
