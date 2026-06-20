# NVIDIA — Nemotron-4, Nemotron-H, Llama-Nemotron, NV-Embed

> **Module 3.4** · NVIDIA's distinct contribution is *systems-level data curation for alignment*
> (Nemotron-4 340B's synthetic-data pipeline), the **Mamba-Transformer hybrid** done at scale
> (Nemotron-H), **efficient-reasoning distillation** (Llama-Nemotron), and a strong
> **encoder-only embedding model** (NV-Embed — the modern life of the BERT branch, 1.2).

**Papers (local in `./papers/`):**
- NVIDIA — *Nemotron-4 340B Technical Report*, 2024. ArXiv
  [2406.11704](https://arxiv.org/abs/2406.11704)
- NVIDIA — *Nemotron-H: A Family of Accurate and Efficient Hybrid Mamba-Transformer Models*,
  2025. ArXiv [2504.03624](https://arxiv.org/abs/2504.03624)
- Bercovich et al. — *Llama-Nemotron: Efficient Reasoning Models*, 2025. ArXiv
  [2505.00949](https://arxiv.org/abs/2505.00949)
- Lee, Chen, et al. — *NV-Embed: Improved Techniques for Training LLMs as Generalist Embedding
  Models*, 2024. ArXiv [2405.17428](https://arxiv.org/abs/2405.17428)

---

## TL;DR

NVIDIA's LLM work spans four directions, each architecturally distinct:

1. **Nemotron-4 340B** — a 340B dense model whose main contribution is a **synthetic-data
   alignment pipeline**: NVIDIA trained a suite of small models (Nemotron-4-340B-Instruct,
   -Reward, -Base) to *generate* the SFT/preference data used to align the flagship. This is the
   "model alignment without humans" thesis, taken to a system.
2. **Nemotron-H** (2025) — the architecturally interesting one: a **hybrid Mamba-Transformer**
   (mostly Mamba/SSM layers, with attention every 4–6 layers) plus **depth-up-scaling** (take a
   pretrained model, insert new layers, continue pretraining to grow depth cheaply). This is
   NVIDIA's entry in the hybrid wave (cf. MiniMax-01 3.5, GLM-4.5 3.6).
3. **Llama-Nemotron** — takes Llama-3 models and **distills reasoning** from a teacher (R1-style)
   + RL, with a focus on *efficient* reasoning (the model decides per-prompt whether to emit a
   long `</think>` trace or answer directly). The architectural lever is a "reasoning mode" toggle, not a new block.
4. **NV-Embed** — an **encoder-only** model (the BERT branch, 1.2) fine-tuned with contrastive
   + instruction techniques for text embeddings/retrieval. The modern, competitive life of the
   bidirectional-encoder shape that LLMs otherwise abandoned.

## The problem before / what each accomplished

### Nemotron-4 340B (2024)
- 340B dense decoder-only, trained on 8T tokens.
- The headline is **alignment via synthetic data**: NVIDIA built Nemotron-4-340B-Reward (a
  reward model), -Instruct (SFT teacher), and used them (plus an older model, HelpSteer) to
  *generate* the SFT and preference data, rather than collecting human labels. The 340B-Instruct
  model is then aligned on this synthetic data. This is a systematization of RLAIF/Constitutional
  AI (4.3) at scale.
- Demonstrated that a fully open (weights + the synthetic-data-generation models *also* open)
  alignment pipeline can produce a competitive chat model — useful for groups without human-label
  infrastructure.

### Nemotron-H (2025) — the hybrid
- A family (8B, 56B, 253B MoE) of **Mamba-Transformer hybrids**: ~75–85% of layers are
  Mamba-style SSM (2.6), with attention layers interleaved every 4–6 SSM layers (the ratio and
  placement are tuned). The goal is the standard hybrid pitch: SSM's `O(T)` compute and
  `O(1)`-decode-memory for the bulk of the model, attention for exact in-context recall.
- **Depth-up-scaling (DUS)**: take a pretrained smaller model (e.g. Nemotron-H-8B), insert new
  (initialized) layers between existing ones to roughly double the depth, and continue
  pretraining. This grows depth *cheaply* by reusing the pretrained weights as warm-start for
  most layers. Combined with width-growth, you get a bigger model at a fraction of from-scratch
  cost.
- Reports matching dense Transformer quality at lower inference latency (the SSM layers are
  faster than attention, especially at long context).

### Llama-Nemotron (2025)
- Takes Llama-3.1-8B/70B/405B as the base, applies **reasoning distillation** (SFT on
  R1/o1-style reasoning traces) + RL, with a key twist: a **dynamic reasoning toggle**. The model
  is trained to operate in two modes — "reasoning" (emit a long trace) and "chat" (answer
  directly) — switchable via a system prompt. The user/model decides per-prompt whether reasoning
  is worth the latency.
- Architecturally minimal (it's Llama-3); the contribution is the *training for efficient
  reasoning* and the per-prompt mode switch.

### NV-Embed (2024)
- A **decoder-only model repurposed as an encoder** for embeddings, via: (a) removing the causal
  mask on the last layer (bidirectional), (b) contrastive fine-tuning on text-pair data with
  instruction prefixes, (c) latent-attention pooling (instead of mean/last-token) to aggregate
  the sequence into a single embedding.
- Topped the MTEB retrieval leaderboard at release. Architecturally it's a reminder that the
  encoder shape (1.2) is alive — and that you can *recover* bidirectionality from a decoder-only
  checkpoint by unmasking the last layer + fine-tuning, rather than training a separate BERT.

## How the architectural pieces work

### Nemotron-H's hybrid layout

A Nemotron-H block stack looks like (schematically):

```
[SSM] [SSM] [SSM] [SSM] [Attn] [SSM] [SSM] [SSM] [SSM] [Attn] …
```

i.e. 4 SSM layers then 1 attention layer, repeated. The attention layers provide the exact-recall
path (2.6); the SSM layers provide cheap long-range mixing. The specific ratio (4:1, 5:1, etc.)
and where to place the attention layers is an active design choice — Nemotron-H's contribution is
showing this works at 8B–253B scale and beats both pure-Mamba (which loses on retrieval) and
pure-Transformer (which is slower at long context) on the quality/latency Pareto.

This is the same design philosophy as MiniMax-01 (3.5, which uses linear attention instead of
SSM but with the same hybrid-with-softmax-attention structure) and GLM-4.5 (3.6). The 2024–2025
hybrid wave converges on "mostly-linear + periodic softmax attention."

### Depth-up-scaling (DUS)

```
original 8B (32 layers):  L1 L2 L3 ... L32
after DUS (56B, ~64 layers):  L1 L1' L2 L2' L3 L3' ... L32 L32'
where L_i' are NEW, randomly-initialized layers inserted between existing ones.
continue pretraining → the new layers learn, the old layers adapt.
```

This is a "grow depth, reuse weights" strategy — cheaper than training the bigger model from
scratch (you keep the pretrained features for half the layers) and more effective than naive
width-scaling for reasoning-heavy tasks (depth helps reasoning). It's adjacent to
"depth-wise scaling" ideas and to Net2Net-style weight initialization.

### NV-Embed's decoder-as-encoder

The tricks that turn a decoder-only LLM into a strong embedding model:
1. **Remove the causal mask** in the last `k` layers (often just the last 1) → bidirectional
   context for the representation.
2. **Latent attention pooling**: learn a small set of "query" tokens that attend over the
   sequence to produce the final embedding, instead of mean-pooling or taking the last token.
   This is more expressive than mean-pooling and avoids the "last token in a causal model only
   sees left context" problem.
3. **Instruction-prefix contrastive training**: train with task-specific prefixes
   ("Represent this sentence for retrieving relevant documents:") so one model serves many
   embedding tasks.

## Architecture diff

| Model | Shape | Attention | SSM/linear | FFN | Notable |
|---|---|---|---|---|---|
| Nemotron-4 340B | decoder-only | GQA | — | dense SwiGLU | synthetic-data alignment pipeline |
| Nemotron-H | decoder-only hybrid | sparse (every 4–6 layers) | **Mamba SSM (most layers)** | SwiGLU | **hybrid + DUS** |
| Llama-Nemotron | Llama-3 (decoder-only) | GQA | — | SwiGLU | reasoning-mode toggle (training, not arch) |
| NV-Embed | decoder-only → encoder | last layer unmasked | — | SwiGLU | latent-attention pooling, contrastive |

## Why it mattered / legacy

- **Nemotron-4's synthetic-data alignment** is a proof-point that the open ecosystem can produce
  frontier-aligned models *without* proprietary human-labeled preference data — a meaningful
  democratization.
- **Nemotron-H is NVIDIA's hybrid bet**, and its appearance alongside MiniMax-01 and GLM-4.5
  confirms the hybrid is a 2025 design trend, not a one-off. The specific SSM:attention ratio
  and the DUS depth-growth trick are reusable.
- **NV-Embed keeps the encoder branch alive** and shows you don't need a separate BERT-trained
  model for embeddings — a decoder LLM + last-layer unmasking + latent pooling + contrastive
  fine-tune is the modern recipe.
- **Llama-Nemotron's efficient-reasoning toggle** anticipates a 2025 theme: not every prompt
  needs a 1000-token reasoning trace; letting the model choose is a real efficiency win.

## Reproduction / verification notes

- Nemotron-4 340B, Nemotron-H (8B variants), Llama-Nemotron, and NV-Embed are **open weights** —
  capabilities verifiable directly. The synthetic-data *pipeline* (Nemotron-4-340B-Reward etc.)
  is also open, which is unusual and valuable.
- Nemotron-H's "beats pure-Transformer at lower latency" claim is benchmark-dependent; verify on
  your own workload, especially for retrieval-heavy tasks where the hybrid's sparse attention can
  hurt.
- DUS's effectiveness is reported but the recipe (where to insert layers, how long to continue
  pretraining) is finicky — treat as "lab recipe" rather than settled science.

## Related in this repo

- The hybrid family: [Mamba (2.6)](../../02-architecture-innovations/06-alternative-architectures/),
  [MiniMax-01 (3.5)](../05-minimax/), [GLM-4.5 (3.6)](../06-glm/).
- The encoder branch NV-Embed extends: [BERT (1.2)](../../01-foundations/03-bert/).
- The reasoning lineage Llama-Nemotron joins: [DeepSeek-R1 (3.1)](../02-deepseek/),
  [Reasoning (4.4)](../../04-training-and-alignment/04-reasoning/).
- Synthetic-data alignment context: [Alignment (4.3)](../../04-training-and-alignment/03-alignment/).
