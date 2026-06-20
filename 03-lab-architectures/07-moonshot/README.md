# Moonshot / Kimi — K1.5, K2, Kimi Linear, K2.5

> **Module 3.7** · Moonshot AI's Kimi family. Added to the curriculum in response to the
> request to cover this lab. **Every claim below is sourced to the paper abstracts (read in
> full before writing); citations are inline.** The Kimi lineage is notable for three distinct
> contributions: (1) **RL scaling for reasoning** (K1.5, concurrent with DeepSeek-R1), (2) the
> **MuonClip optimizer with QK-clip** for stable large-MoE training (K2), and (3) **Kimi Delta
> Attention (KDA)**, a new linear-attention module that the paper reports *outperforms full
> attention* under fair comparison (Kimi Linear).

**Papers (local in `./papers/`):**
- Kimi Team — *Kimi k1.5: Scaling Reinforcement Learning with LLMs*, 2025. ArXiv
  [2501.12599](https://arxiv.org/abs/2501.12599)
- Kimi Team — *Kimi K2: Open Agentic Intelligence*, 2025. ArXiv
  [2507.20534](https://arxiv.org/abs/2507.20534)
- Kimi Team — *Kimi Linear: An Expressive, Efficient Attention Architecture*, 2025. ArXiv
  [2510.26692](https://arxiv.org/abs/2510.26692)
- Kimi Team — *Kimi K2.5: Visual Agentic Intelligence*, 2026. ArXiv
  [2602.02276](https://arxiv.org/abs/2602.02276)

> **Sourcing note.** The explanations below are derived from the verbatim abstracts of these four
> papers (fetched from the arXiv API). Where the abstract is silent on a detail, this module says
> so explicitly rather than inferring. For full architectural detail (layer counts, exact
> hyperparameters), consult the downloaded PDFs.

---

## TL;DR (from the abstracts)

| Paper | Headline (as stated by the authors) |
|---|---|
| **K1.5** (Jan 2025) | An RL-trained multimodal LLM for reasoning; "long context scaling and improved policy optimization methods are key ingredients"; explicitly *does not* rely on MCTS, value functions, or process reward models. Reports matching OpenAI o1 (e.g. 77.5 AIME, 96.2 MATH-500). Also introduces **long2short** methods that distill long-CoT capability into short-CoT models. |
| **K2** (Jul 2025) | A **1T-total / 32B-active MoE**. Proposes the **MuonClip optimizer** (Muon + a "QK-clip" technique) to address training instability; pretrained on **15.5T tokens with zero loss spike**. Post-training includes a large-scale agentic data synthesis pipeline + joint RL. Strong on agentic/SWE benchmarks (65.8 SWE-Bench Verified). |
| **Kimi Linear** (Oct 2025) | A hybrid linear-attention architecture whose core is **Kimi Delta Attention (KDA)** — extends Gated DeltaNet with finer-grained gating. The paper reports KDA+MLA hybrid *outperforms full MLA* under identical training recipe, with **75% KV-cache reduction** and **up to 6× decoding throughput at 1M context**. 3B active / 48B total. |
| **K2.5** (Feb 2026) | A multimodal agentic model emphasizing **joint text-vision optimization** (joint pretraining, "zero-vision SFT", joint text-vision RL). Introduces **Agent Swarm**, a self-directed parallel agent orchestration framework; reports up to 4.5× latency reduction over single-agent baselines. |

## The Kimi lineage / evolution path

```
K1.5 (Jan 2025) ── RL scaling for reasoning (no MCTS/value/PRM), long2short
   │
   ├── K2 (Jul 2025) ── 1T MoE, MuonClip+QK-clip optimizer, agentic data synth + joint RL
   │      │
   │      └── K2.5 (Feb 2026) ── joint text-vision, Agent Swarm orchestration
   │
   └── Kimi Linear (Oct 2025) ── KDA linear attention + MLA hybrid (efficiency track)
```

Two tracks diverge from the K1.5 reasoning foundation: a **scale/agentic track** (K2 → K2.5) and
an **efficiency/attention track** (Kimi Linear). The attention track is the architecturally
distinctive one and connects directly to the hybrid-attention theme of modules 2.6, 3.4, 3.5.

---

## Kimi K1.5 — RL scaling for reasoning

> Source: abstract of [2501.12599](https://arxiv.org/abs/2501.12599).

### What it accomplished (per the abstract)

- A multimodal LLM trained with RL, achieving "state-of-the-art reasoning performance across
  multiple benchmarks and modalities," reported as **77.5 on AIME, 96.2 on MATH 500, 94th
  percentile on Codeforces, 74.9 on MathVista** — stated to match OpenAI's o1.
- The paper frames its contribution as evidence that "scaling reinforcement learning unlocks a
  new axis for the continued improvement of artificial intelligence," because RL lets LLMs "scale
  their training data by learning to explore with rewards" (where pretraining is limited by
  available text data).
- **long2short methods**: "use long-CoT techniques to improve short-CoT models," reported to
  yield SOTA short-CoT results (60.8 AIME, 94.6 MATH500, 47.3 LiveCodeBench), "outperforming
  existing short-CoT models such as GPT-4o and Claude Sonnet 3.5 by a large margin (up to +550%)."

### How it works (per the abstract)

The abstract is explicit about what K1.5 does *not* use and what it does:

- **Key ingredients stated**: "long context scaling and improved policy optimization methods."
- **Explicitly not used**: "more complex techniques such as Monte Carlo tree search, value
  functions, and process reward models." This is the same minimalist-RL philosophy as
  DeepSeek-R1's GRPO (4.4 / 3.1) — avoid the heavy machinery of earlier reasoning-RL work
  (AlphaCode-style MCTS, process reward models). The paper calls this "a simplistic, effective
  RL framework."
- **long2short**: the abstract describes using long-CoT techniques to improve short-CoT models —
  i.e., distilling the capability of a long-reasoning model back into a faster short-reasoning
  one. (The abstract does not give the exact mechanism; this is the one place where the
  high-level description is all the abstract provides.)

### Where it sits in the curriculum

K1.5 is **concurrent with DeepSeek-R1** (both Jan 2025) and makes the same conceptual point:
reasoning can be elicited by RL with verifiable rewards, *without* MCTS/value
functions/process-reward-models. The two papers independently arrived at the minimalist-RL
thesis, which is strong evidence for it. See [Reasoning (4.4)](../../04-training-and-alignment/04-reasoning/)
and [DeepSeek-R1 (3.1)](../02-deepseek/) for the parallel story.

---

## Kimi K2 — MuonClip optimizer + agentic MoE

> Source: abstract of [2507.20534](https://arxiv.org/abs/2507.20534).

### What it accomplished (per the abstract)

- A **Mixture-of-Experts LLM with 32 billion activated parameters and 1 trillion total
  parameters** — i.e. ~3% active, an aggressively sparse MoE.
- Pretrained on **15.5 trillion tokens "with zero loss spike"** — the abstract emphasizes
  training stability as a headline result.
- "State-of-the-art performance among open-source non-thinking models, with strengths in agentic
  capabilities." Reported numbers: 66.1 Tau2-Bench, 76.5 ACEBench (En), 65.8 SWE-Bench Verified,
  47.3 SWE-Bench Multilingual, 53.7 LiveCodeBench v6, 49.5 AIME 2025, 75.1 GPQA-Diamond, 27.1
  OJBench — "all without extended thinking."
- Checkpoints (base + post-trained) released.

### How it works (per the abstract)

Two named technical contributions:

1. **MuonClip optimizer**. The abstract states K2 "propose[s] the MuonClip optimizer, which
   improves upon Muon with a novel QK-clip technique to address training instability while
   enjoying the advanced token efficiency of Muon." So: MuonClip = Muon (a recent optimizer
   gaining traction for LLM training) **+ a "QK-clip" technique** that targets training
   instability. The name "QK-clip" suggests it clips or constrains something in the Q/K
   (query/key) path of attention to prevent the attention logits from diverging — a known
   failure mode in large-model training (attention entropy collapse / explosion). The abstract
   credits this combination for the "zero loss spike" result at 15.5T tokens. *(The abstract
   does not give the exact clipping rule; consult the PDF for the precise mechanism.)*
2. **Post-training pipeline**: "a multi-stage post-training process, highlighted by a large-scale
   agentic data synthesis pipeline and a joint reinforcement learning (RL) stage, where the model
   improves its capabilities through interactions with real and synthetic environments." So K2's
   post-training is agentic-data-synthesis + joint RL — distinct from pure preference-based
   alignment (DPO/RLHF, 4.3) and oriented toward tool-use / agent capability.

### Architecture diff (vs. the consensus stack)

| Aspect | Consensus (Qwen2.5/Llama-3) | **Kimi K2** (per abstract) |
|---|---|---|
| FFN | dense or MoE | **1T-total / 32B-active MoE** (~3% active — very sparse) |
| Optimizer | AdamW | **MuonClip (Muon + QK-clip)** |
| Training stability claim | (varies) | **"zero loss spike" on 15.5T tokens** |
| Post-training | SFT + DPO/RLHF | **agentic data synthesis + joint RL** |
| Focus | general/chat | **agentic / SWE** |

The **optimizer** is K2's most novel architectural-adjacent contribution — most labs use AdamW,
and Muon-variant optimizers for frontier-scale training are new. The QK-clip idea (stabilizing
attention specifically) connects to the broader theme that attention-logit instability is a key
deep-training failure mode.

### Where it sits in the curriculum

K2 extends the MoE story (2.5) to extreme sparsity (3% active) and adds an optimizer-level
innovation. The agentic-data-synthesis + joint-RL post-training is a 2025 pattern also seen in
DeepSeek-V3.2 (below) and GLM-4.5 — "agentic capability via RL with environment interaction"
is replacing "instruction-following via preference RL" as the post-training frontier.

---

## Kimi Linear — Kimi Delta Attention (KDA)

> Source: abstract of [2510.26692](https://arxiv.org/abs/2510.26692). **This is the
> architecturally most distinctive Kimi paper.**

### What it accomplished (per the abstract)

- A "hybrid linear attention architecture that, for the first time, outperforms full attention
  under fair comparisons across various scenarios — including short-context, long-context, and
  reinforcement learning (RL) scaling regimes." The "for the first time" / "under fair
  comparisons" framing is the paper's headline claim: prior linear-attention work (2.6, 3.5)
  traded quality for efficiency; KDA claims to *not*.
- Concrete efficiency wins stated: "reducing KV cache usage by up to 75% and achieving up to 6
  times decoding throughput for a 1M context," vs. full MLA.
- Model size: "3B activated parameters and 48B total parameters," using "a layerwise hybrid of
  KDA and Multi-Head Latent Attention (MLA)."
- Open-sourced: KDA kernel, vLLM implementation, pretrained + instruction-tuned checkpoints.

### How it works (per the abstract)

The core module is **Kimi Delta Attention (KDA)**, described as:

> "an expressive linear attention module that extends Gated DeltaNet with a finer-grained gating
> mechanism, enabling more effective use of limited finite-state RNN memory."

So KDA's lineage is: **DeltaNet → Gated DeltaNet → KDA**. DeltaNet and Gated DeltaNet are
recent linear-RNN / linear-attention variants (the delta-rule family — a learned, gated update
to a fixed-size recurrent state, conceptually adjacent to Mamba's selective SSM, 2.6). KDA's
contribution over Gated DeltaNet is the **"finer-grained gating mechanism"** that lets the
fixed-size state store more useful information ("more effective use of limited finite-state RNN
memory").

The abstract also describes a **bespoke chunkwise algorithm** for hardware efficiency, based on
"a specialized variant of the Diagonal-Plus-Low-Rank (DPLR) transition matrices, which
substantially reduces computation compared to the general DPLR formulation while remaining more
consistent with the classical delta rule." This is the kernel-level contribution: a tailored
parallel-scan formulation that makes the recurrence trainable at scale (analogous to how
FlashAttention's tiling made softmax-attention trainable at scale, 2.4, and Mamba's
prefix-scan did for SSMs, 2.6).

**Hybrid with MLA.** The architecture is "a layerwise hybrid of KDA and Multi-Head Latent
Attention (MLA)" — i.e. some layers use KDA (linear, fixed-state), some use MLA (DeepSeek-V2's
low-rank attention, 3.1). This places Kimi Linear squarely in the hybrid family (2.6, 3.4, 3.5,
3.6): mostly-linear layers for `O(T)` compute and fixed decode memory, with softmax-attention
layers (here MLA, not vanilla GQA) for exact recall.

### Architecture diff

| Aspect | Full MLA (DeepSeek, 3.1) | **Kimi Linear (KDA + MLA hybrid)** |
|---|---|---|
| Attention per layer | MLA everywhere | **KDA (linear) on most layers + MLA on some** |
| Compute (linear layers) | `O(T²)` | `O(T)` |
| KV cache | already small (MLA) | **75% smaller than full MLA** |
| 1M-context decode throughput | baseline | **up to 6× faster** |
| Quality vs full attention | (MLA ≈ MHA) | **abstract claims *outperforms* full MLA** |

### Where it sits in the curriculum

Kimi Linear is the **third major entry in the 2025 hybrid-attention wave** (after MiniMax-01's
Lightning Attention, 3.5, and NVIDIA's Nemotron-H Mamba hybrid, 3.4), and it's the first to
*claim* a quality *win* (not just parity) over full attention under fair comparison. Its use of
MLA (not vanilla attention) for the softmax path is notable — it combines the two big
attention-efficiency ideas of 2024–2025 (MLA's low-rank compression, 3.1, *and* linear attention's
fixed-state recurrence, 2.6) in one model.

---

## Kimi K2.5 — multimodal agentic + Agent Swarm

> Source: abstract of [2602.02276](https://arxiv.org/abs/2602.02276).

### What it accomplished (per the abstract)

- An "open-source multimodal agentic model" with "state-of-the-art results across various
  domains including coding, vision, reasoning, and agentic tasks."
- **Agent Swarm**: "a self-directed parallel agent orchestration framework that dynamically
  decomposes complex tasks into heterogeneous sub-problems and executes them concurrently."
  Reports "up to 4.5× latency reduction over single-agent baselines."
- Post-trained checkpoint released.

### How it works (per the abstract)

The emphasis is **joint text-vision optimization** so "two modalities enhance each other,"
comprising three named techniques:

1. **joint text-vision pre-training**,
2. **zero-vision SFT** (the abstract does not define this term; likely an SFT stage that
   initializes vision capability without prior vision supervision — but this is inference; the
   abstract only names it),
3. **joint text-vision reinforcement learning**.

This is the **native-multimodal-from-scratch** philosophy (cf. Gemini, 3.2) extended to RL: not
bolting a vision encoder onto a text LLM, but training text and vision jointly through
pretraining *and* RL. The Agent Swarm contribution is at the *inference/orchestration* layer
rather than the model architecture — a reminder that "agentic intelligence" is increasingly a
systems property, not just a weights property.

### Where it sits in the curriculum

K2.5 connects module 3.7 to the multimodal (3.2 Gemini) and agentic-RL (DeepSeek-V3.2, GLM-4.5)
themes. Architecturally it's an evolution of K2; the distinctive contributions are the
joint-modal training and the Agent Swarm orchestration.

---

## Why Moonshot / Kimi matters for this curriculum

- **K1.5** is the *second* independent existence proof (with DeepSeek-R1) that minimalist RL
  (no MCTS/value/PRM) elicits reasoning — strengthens the 4.4 thesis.
- **K2's MuonClip / QK-clip** is a genuinely new *optimizer-level* contribution (most
  architectural innovation is at the layer level; this is at the training-algorithm level) and
  directly addresses the attention-instability failure mode.
- **Kimi Linear's KDA** is the strongest claim yet in the hybrid-attention line — *outperforms*
  full attention rather than just matching it at lower cost. It also uniquely combines KDA
  (linear) *with MLA* (DeepSeek's low-rank softmax attention), bridging the two efficiency ideas.
- The Kimi lineage shows the 2025 bifurcation: a **scale+agentic track** (K2→K2.5) and an
  **efficiency+attention track** (Kimi Linear), both descending from the K1.5 reasoning
  foundation.

## Reproduction / verification notes

- All four papers are **open-access on arXiv** and three ship **open weights** (K2 base+post-
  trained, Kimi Linear checkpoints, K2.5 post-trained). Capabilities are verifiable.
- The Kimi Linear "outperforms full attention under fair comparisons" claim is the strongest and
  most worth scrutinizing — verify on your own workload, as "fair comparison" definitions vary.
  The 75% KV-cache and 6× throughput claims are mechanical and more directly verifiable.
- K2's "zero loss spike" is a training-dynamics claim; not independently reproducible without
  the full run, but the released base checkpoint is consistent with stable training.

## Related in this repo

- The parallel reasoning-RL story: [DeepSeek-R1 (3.1)](../02-deepseek/), [Reasoning (4.4)](../../04-training-and-alignment/04-reasoning/).
- The hybrid-attention family KDA joins: [Mamba (2.6)](../../02-architecture-innovations/06-alternative-architectures/),
  [MiniMax-01 (3.5)](../05-minimax/), [Nemotron-H (3.4)](../03-nvidia/).
- MLA (which Kimi Linear hybridizes with): [DeepSeek-V2 (3.1)](../02-deepseek/).
- The MoE + agentic-RL post-training pattern: [DeepSeek-V3.2 (3.1)](../02-deepseek/), [GLM-4.5 (3.6)](../06-glm/).
