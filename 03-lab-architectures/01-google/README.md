# Google — PaLM, Chinchilla, Gemini

> **Module 3.2 ⭐** · Google's architectural contributions are less "a single new component" and
> more *the scaling-law framework that told everyone how to train* (Chinchilla) plus
> *parallelism tricks in the FFN* (PaLM) plus *native multimodality & long context* (Gemini).
> Chinchilla in particular is the most influential *training* result of the era.

**Papers (local in `./papers/`):**
- Chowdhery, Narang, Devlin, … — *PaLM: Scaling Language Modeling with Pathways*, 2022/2023.
  ArXiv [2204.02311](https://arxiv.org/abs/2204.02311)
- Hoffmann, Borgeaud, Mensch, … — *Training Compute-Optimal Large Language Models*
  (Chinchilla), 2022. ArXiv [2203.15556](https://arxiv.org/abs/2203.15556)
- Gemini Team, Google — *Gemini: A Family of Highly Capable Multimodal Models*, 2023.
  ArXiv [2312.11805](https://arxiv.org/abs/2312.11805)

**Diagram:** [`chinchilla-scaling.svg`](../../assets/svg/chinchilla-scaling.svg)

---

## TL;DR

- **PaLM** (540B, 2022): scaled the decoder-only Transformer with **Pathways** (Google's
  model-parallel training system) and a small twist — **parallel computation in the FFN**
  (`FFN(x) = FFN(LN(x)) + x`, attention and FFN in parallel rather than sequential). Mostly a
  "we can scale" demo, but the parallel-FFN trick survives in some later designs.
- **Chinchilla** (70B, 2022): the *real* contribution is the **compute-optimal scaling law** —
  showing that for fixed compute you should scale parameters and data *equally* (~20 tokens per
  parameter). GPT-3 was heavily undertrained; Chinchilla 70B beat GPT-3 175B using less compute.
  This single result reshaped every lab's training budget. *(Scaling laws are covered in full in
  module 4.1; this module focuses on the architectural side.)*
- **Gemini** (2023): Google's flagship family — **native multimodality** (text, image, audio,
  video trained jointly from the start, not bolted on) and very long context. The architecture
  is not fully public, but the *design philosophy* (multimodal-from-scratch, long context via
  efficient attention, dense + MoE variants across sizes) is influential.

## The problem before / what each accomplished

### PaLM (2022)
- Demonstrated training a 540B dense model on 6144 TPU v4 chips via **Pathways** — at the time,
  one of the largest efficient training runs. Established that the decoder-only recipe (1.3)
  scales smoothly to 540B.
- Showed **few-shot / chain-of-thought capabilities** emerging at scale (a 540B model does much
  better at multi-step reasoning than 8B/62B variants — early evidence of "emergence," later
  complicated by Schaeffer et al. 2023 but directionally real).
- The parallel-FFN tweak: `y = x + FFN(LN(x))` *and* `y = y + Attn(LN(x))` combined so the FFN
  and attention run in parallel rather than sequentially. Saves a residual+LN round-trip;
  marginal quality impact, small efficiency gain. Adopted by some (GPT-J, some PaLM descendants)
  but not universal.

### Chinchilla (2022) — the training-law paper
- **The headline result**: re-ran Kaplan's scaling-law study (4.1) with proper per-`(N, D)`
  learning-rate schedules and corrected FLOP estimation. Found the compute-optimal point scales
  `N` and `D` *equally* — about **20 tokens per parameter**. Kaplan's earlier reading ("scale
  params faster than data") was biased by an unmatched LR schedule.
- **Consequence**: GPT-3 (175B params, ~300B tokens, ~1.7 tok/param) was *heavily undertrained*.
  Chinchilla (70B params, 1.4T tokens, ~20 tok/param) beats GPT-3 175B on most benchmarks using
  *less* compute.
- Reshaped every lab's training budget: the field pivoted from "build the biggest model you can"
  to "build the biggest *data set* you can, for a given compute budget." Llama-2 (2023) and
  especially Llama-3 (2024) follow the Chinchilla prescription (and then overtrain beyond it).

### Gemini (2023)
- **Native multimodality**: trained from the start on text + image + audio + video interleaved in
  the same sequence, with a single Transformer over tokenized multimodal input. Earlier
  "multimodal" models (LLaVA, Flamingo) bolted a vision encoder onto a text LLM; Gemini trains
  them jointly. This is the design choice most copied by 2024+ multimodal flagships.
- **Long context**: Gemini 1.5 Pro shipped **1M-token context** (and 2M experimentally) — the
  first widely-available model at that scale. The mechanism (per Google's 1.5 report) is a
  combination of efficient attention, ring-attention-style distributed context, and heavy
  infrastructure; the *architectural* details are not fully public.
- **Dense + MoE variants** across the Nano/Flash/Pro/Ultra sizes — the family demonstrates that
  the same training recipe scales from on-device to flagship via the MoE/dense toggle (2.5).

## How the architectural pieces work

### PaLM's parallel FFN

Standard block (1.0): `x → LN → Attn → +x → LN → FFN → +x`. Two sequential sublayers.
PaLM: `x → LN → (Attn, FFN in parallel) → +x`. One fused sublayer.

```
classic:    h = x + Attn(LN(x));    h = h + FFN(LN(h))
PaLM:       h = x + Attn(LN(x)) + FFN(LN(x))     ← single shared LN, parallel branches
```

Trade-off: the FFN doesn't see the attention output (and vice versa) within the same layer, so
information flow is slightly different. Empirically ~neutral on quality, slightly faster. Not a
load-bearing innovation — most subsequent models stayed sequential — but a useful reminder that
the "two sublayers" structure is a convention, not a requirement.

### Chinchilla's law (brief; full treatment in 4.1)

$$L(N, D) = E + \frac{A}{N^\alpha} + \frac{B}{D^\beta}, \quad \text{with } \alpha/\beta \approx 1$$

The optimal allocation for compute `C = 6·N·D` is `N* ∝ C^{0.5}`, `D* ∝ C^{0.5}` — i.e. scale
equally, ~20 tokens/param. See [module 4.1](../../04-training-and-alignment/01-scaling-laws/)
for the full derivation and the 2024 "overtraining" refinement.

### Gemini's multimodal-from-scratch

The architectural detail Google has disclosed: all modalities are tokenized into a common
sequence (images via a vision tokenizer, audio via a similar encoder), and a single Transformer
processes the interleaved stream. The key contrast with bolt-on multimodality:

- **Bolt-on** (LLaVA-style): freeze a vision encoder (CLIP/SigLIP), project its embeddings into
  the LLM's space, fine-tune the LLM on image-text pairs. Cheap, but the LLM doesn't "see" images
  natively — it sees a projection.
- **Native** (Gemini-style): train the vision tokenizer *with* the LLM from the start, on
  interleaved multimodal sequences. The model learns cross-modal attention from scratch.

Native is more expensive but gives better cross-modal grounding; it's the direction most 2024+
frontier multimodal models moved.

## Architecture diff (Google's lineage)

| Model | Shape | Attention | FFN | Multimodal | Context |
|---|---|---|---|---|---|
| PaLM (2022) | decoder-only | MHA (later MQA in PaLM-2) | SwiGLU, parallel | text only | 2k |
| Chinchilla (2022) | decoder-only | MHA | dense | text only | standard |
| Gemini 1.0 (2023) | decoder-only (some variants enc-dec) | efficient attention (details N/A) | dense/MoE per size | **native** | long |
| Gemini 1.5 (2024) | same | **ring attention** + efficient | dense/MoE | native | **1M–2M** |

## Why it mattered / legacy

- **Chinchilla is the most-cited training result of the era.** Every model trained after
  mid-2022 used ~20 tok/param as the baseline (and many now overtrain far beyond it). The
  Kaplan→Chinchilla→overtraining arc is the spine of module 4.1.
- **Native multimodality** set the template: by 2024, "train text + vision + audio jointly from
  scratch" became the default for frontier multimodal models (GPT-4o, Gemini, Qwen-VL, GLM-4V).
- **Pathways + long-context infrastructure** underpins the 1M+ context era; even where the
  *architecture* is standard, the *systems* work (ring attention, distributed KV cache, expert
  parallelism) is what makes it deployable. Google's contribution here is as much systems as
  architecture.

## Reproduction / verification notes

- Chinchilla's law reproduces in published re-fits; the ~20 tok/param prescription is robust. The
  2024 "overtraining" refinement (train small models far past Chinchilla for cheaper inference)
  is also well-reproduced (Llama-3, Qwen2.5).
- PaLM and Gemini are **not open-weights**, so their capabilities are reported, not independently
  verified at the weights level. Chinchilla's *recipe* is reproducible (and was, by Llama-2 etc.).
- Gemini's architectural details are partially undisclosed; treat specifics ("ring attention",
  "MoE in Pro") as Google-reported. The *design philosophy* (native multimodal, long context) is
  the verifiable contribution.

## Figures

- [`chinchilla-scaling.svg`](../../assets/svg/chinchilla-scaling.svg) — Kaplan vs Chinchilla vs
  the 2024 overtraining turn.

## Related in this repo

- Scaling laws in full: [Scaling laws (4.1)](../../04-training-and-alignment/01-scaling-laws/).
- The MoE dimension toggle: [MoE (2.5)](../../02-architecture-innovations/05-mixture-of-experts/).
- The DeepSeek template that crystallized the post-Chinchilla open recipe: [DeepSeek (3.1)](../02-deepseek/).
