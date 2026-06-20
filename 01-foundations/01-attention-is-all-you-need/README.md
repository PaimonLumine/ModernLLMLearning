# Attention Is All You Need — Vaswani et al. (2017)

> **Module 1.1 ⭐** · The seed paper. Every model in Phase 3 descends from this architecture;
> every module in Phase 2 is a swap of one of its components.

**Paper:** Vaswani, Shazeer, Parmar, Uszkoreit, Jones, Gomez, Kaiser, Polosukhin — *Attention Is
All You Need*, NeurIPS 2017.
**ArXiv:** [1706.03762](https://arxiv.org/abs/1706.03762)
**Local:** [`papers/vaswani2017-attention-is-all-you-need.pdf`](./papers/vaswani2017-attention-is-all-you-need.pdf)

![diagram](../../assets/svg/attention-is-all-you-need.svg)

---

## TL;DR

The authors threw out recurrence and convolution entirely and built a sequence transducer from
**attention + feed-forward layers alone**, with **sinusoidal positional encodings** to inject
order. The result trained faster (fully parallel across positions, no sequential RNN bottleneck),
reached SOTA on WMT English→German/French translation, and — though nobody quite realized it in
2017 — gave the world a decoder stack that, scaled up, would become the LLM.

## The problem before

- **RNNs / LSTMs** were the dominant sequence model. They are inherently sequential: position `t`
  can't be computed until `t-1` is done, so training does not parallelize across the time axis.
  They also forget long dependencies (the exact problem "attention" mechanisms had been bolted on
  to fix).
- **Convolutional seq2seq** (ConvS2S) parallelized but needed many layers to get a large receptive
  field — mixing distant tokens was expensive.
- **Content-based attention** existed (Bahdanau 2014, Luong 2015) but only *as an add-on* to an
  RNN encoder/decoder. The RNN was still the backbone.

So the bottleneck was: **you can have parallelism (conv) or long-range mixing (RNN+attn), but not
both cheaply.** Vaswani et al. asked: what if attention alone, with no recurrence, is enough?

## What it accomplished

1. **SOTA translation** at a fraction of the training cost. Base model (65M, 100k steps):
   EN→DE 27.3 BLEU, EN→FR 38.1 BLEU — beating the prior best ensembles while training in ~12 hrs
   on 8× P100 (base) vs. days on far more hardware for the prior SOTA.
2. **Fully parallel training**: the encoder sees all positions at once; the decoder sees all
   *training* positions at once (teacher forcing). This is what made scaling to billions of
   parameters economically feasible — the lineage that became GPT-3, Chinchilla, etc.
3. **Interpretable attention**: heads visibly learned syntactic and coreference structure
   (Section 5.4), which sold the community that attention was not just a hack but a *real* routing
   mechanism.
4. **Generalization of "attention"** from a bolt-on to the *only* mixing operation, with a clean
   algebraic form that later work could modify component-by-component.

## How it works — the four ideas

### 1. Scaled dot-product attention

$$\text{Attention}(Q,K,V) = \mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right) V$$

- `Q` (queries), `K` (keys) are `T×d_k`; their product is the `T×T` **attention matrix** —
  how much each position should attend to each other.
- `V` (values) are `T×d_v`; the softmax-weighted sum is the output, `T×d_v`.
- **Scaling by `1/√d_k`**: without it, large `d_k` makes the dot products large, pushing softmax
  into saturation (one-hot rows → vanishing gradients). The scale keeps variance ≈ 1. *This is the
  only mathematical subtlety in the whole paper and it is load-bearing.*

Why dot-product and not additive (Bahdanau) attention? The paper shows dot-product is
asymptotically identical to additive attention but **much faster in practice** because it is a
single fused matmul on GPUs (the inset in the diagram). This is also why FlashAttention (2.4) can
later fuse the *whole* softmax-attention into one kernel — the formulation is GPU-friendly by
construction.

### 2. Multi-head attention

Instead of one `d_model`-wide attention, run `n_heads` parallel `d_k = d_model / n_heads`-wide
attentions and concatenate:

$$\text{MHA}(x) = \text{Concat}(\text{head}_1,\dots,\text{head}_h)\, W_O$$

Each head can specialize in a different relation (one head might align verbs to subjects, another
coreferent pronouns, another local adjacency). Empirically, ablating heads post-hoc shows many are
redundant — which is *exactly* the observation that motivates MQA/GQA (2.4) and MLA (3.1).

### 3. Sinusoidal positional encoding

Attention is permutation-equivariant — `softmax(QK^T)V` gives the same answer no matter how you
order the input. To let the model know token *positions*, the authors **add** a fixed
position-dependent vector to each input embedding:

$$PE_{(pos,2i)} = \sin(pos / 10000^{2i/d_{model}}), \quad
  PE_{(pos,2i+1)} = \cos(pos / 10000^{2i/d_{model}})$$

The cleverness: for any fixed offset `k`, `PE_{pos+k}` is a linear function of `PE_{pos}` (a 2×2
rotation per frequency pair). The model can therefore learn to attend by *relative* offset, not
just absolute position. This idea — that relative position is what matters — is the seed of
**RoPE** (2.3), which bakes relative position directly into the `QK^T` product via rotation, and
**ALiBi** (2.3), which adds a position-distance bias to the attention scores.

### 4. The encoder–decoder shape + cross-attention

- The **encoder** is a stack of blocks, each = `{MHA (bidirectional) → Add+LN → FFN → Add+LN}`,
  post-LN. Produces one vector per input position.
- The **decoder** is a stack of blocks, each adds a *second* attention sublayer:
  `{Masked-MHA → Add+LN → Cross-Attention → Add+LN → FFN → Add+LN}`. The cross-attention uses
  **Q from the decoder, K and V from the encoder** — this is how the decoder "looks at" the source
  sentence.
- **Causal mask** in the decoder self-attention (lower-triangular `-∞`) so position `t` can't see
  future tokens — required for autoregressive generation.

This shape was designed for translation (src→tgt). The key historical move (GPT, 1.3) was to
observe that for *single-stream* language modeling you don't need the encoder or cross-attention
at all — **delete both, keep the masked self-attention decoder, predict next token**. That is the
shape of every model in Phase 3.

## Architecture diff vs. what came before

| Aspect | RNN+attn seq2seq (2014–16) | **Transformer (2017)** |
|---|---|---|
| Backbone | LSTM / GRU (sequential) | **Attention + FFN only** |
| Parallelism across time | none | **full (training)** |
| Long-range mixing | via chained hidden states | **direct (any pos → any pos in O(1) hops)** |
| Position info | implicit in RNN state | **explicit additive sinusoidal PE** |
| Attention role | bolt-on to align encoder/decoder | **the only mixing op** |

## Architecture diff vs. what came after (what Phase 2 changes)

| Component in 2017 paper | Status in 2025 LLMs | Replaced by (module) |
|---|---|---|
| Sinusoidal PE (additive, absolute) | abandoned | **RoPE** (2.3), ALiBi (2.3) |
| LayerNorm, **post**-LN | abandoned for deep models | **RMSNorm, pre-LN** (2.1) |
| ReLU FFN, `d_ff=4·d_model` | mostly abandoned | **SwiGLU** (2.2) |
| Full MHA (`n_kv=n_heads`) | reduced | **GQA / MQA** (2.4), MLA (3.1) |
| Naive softmax-attention kernel | still mathematically same; kernel replaced | **FlashAttention −2/−3** (2.4) |
| Encoder + decoder + cross-attn | deleted for LLMs | **decoder-only** (1.3) |
| Dense FFN | replaced in flagship models | **MoE** (2.5) |

## Why it mattered / legacy

- **The substrate**: every Phase-3 model is literally a stack of *these* blocks with components
  swapped. If you understand this paper + module 1.0, you understand the skeleton of GPT-4.
- **The scaling story starts here**: the parallelism that made attention attractive for
  translation is the *same* parallelism that made 10²²-FLOP pretraining possible. Kaplan's scaling
  laws (4.1) would have been moot on an RNN.
- **The "attention is enough" thesis**: vindicated spectacularly. The 2017 worry was "can attention
  really replace recurrence?" By 2020 the worry had inverted: "is recurrence ever worth it?" (The
  2023 SSM/Mamba line, 2.6, is the first serious challenge — and even it usually gets *hybridized*
  back into attention, see MiniMax-01 3.5 and Nemotron-H 3.4.)

## Reproduction / verification notes

- The WMT'14 En→De/En→FR numbers are reproducible from the open-source Transformer base/big
  configs (e.g. the `tensor2tensor` / `fairseq` recipes). They are not in dispute.
- The claim that "attention heads learn syntax" (§5.4) is qualitative and famously *not* robust to
  perturbation — later mech-interp work complicated the picture. Treat it as suggestive, not
  proven.

## Figures

- [`attention-is-all-you-need.svg`](../../assets/svg/attention-is-all-you-need.svg) — the diagram
  above; encoder + decoder + cross-attention + the scaled-dot-product inset.

## Further reading inside this repo

- The shared vocabulary is in [Transformer Anatomy (1.0)](../02-transformer-anatomy/).
- Every red note in the diagram is resolved in [Phase 2](../../02-architecture-innovations/).
- Why the encoder/cross-attention got deleted: [GPT family (1.3)](../04-gpt-family/).
