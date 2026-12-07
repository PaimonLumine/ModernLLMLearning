# Moonshot / Kimi — K1.5, K2, Kimi Linear, K2.5, K3, K3.1 Pro

> **Module 3.7** · Moonshot AI's Kimi family. **Claims are sourced to paper abstracts/PDFs
> (read in full before writing), with model-card claims marked separately.** The Kimi lineage is
> notable for: (1) **RL scaling for reasoning** (K1.5, concurrent with DeepSeek-R1), (2) the
> **MuonClip optimizer with QK-clip** for stable large-MoE training (K2), (3) **Kimi Delta
> Attention (KDA)**, a linear-attention module the paper reports *outperforms full attention*
> under fair comparison (Kimi Linear), and (4) **Kimi K3** — a 2.8T/104B MoE that combines KDA,
> **Attention Residuals (AttnRes)**, and **Stable LatentMoE** for ~2.5× scaling efficiency over
> K2, with **K3.1 Pro** replacing K3's periodic Gated MLA layers with **Gated DSA** for cheaper
> long-context attention.

**Papers (local in `./papers/`):**
- Kimi Team — *Kimi k1.5: Scaling Reinforcement Learning with LLMs*, 2025. ArXiv
  [2501.12599](https://arxiv.org/abs/2501.12599)
- Kimi Team — *Kimi K2: Open Agentic Intelligence*, 2025. ArXiv
  [2507.20534](https://arxiv.org/abs/2507.20534)
- Kimi Team — *Kimi Linear: An Expressive, Efficient Attention Architecture*, 2025. ArXiv
  [2510.26692](https://arxiv.org/abs/2510.26692)
- Kimi Team — *Kimi K2.5: Visual Agentic Intelligence*, 2026. ArXiv
  [2602.02276](https://arxiv.org/abs/2602.02276)
- Kimi Team — *Kimi K3: Open Frontier Intelligence*, 2026. ArXiv
  [2607.24653](https://arxiv.org/abs/2607.24653)
  Local: [`papers/kimi-team2026-kimi-k3-open-frontier-intelligence.pdf`](./papers/kimi-team2026-kimi-k3-open-frontier-intelligence.pdf)
  *(verified via arXiv API; v2 submitted 27 Jul 2026)*
- Moonshot AI — *Kimi K3.1 Pro* model card, 2026.
  [huggingface.co/moonshotai/Kimi-K3.1-Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro)
  *(No K3.1 Pro paper is linked from the card; the card/tech blog is the primary source, so
  K3.1 Pro-specific claims are **lab-reported, not paper-verified**.)*

> **Sourcing note.** Sections through K2.5 are derived from the verbatim abstracts. **Kimi K3** is
> grounded in its abstract and full PDF (read in full). **Kimi K3.1 Pro** is grounded only in its
> model card, and its benchmark numbers are transcribed from that card's tables with attribution.
> Where a source is silent on a detail, this module says so rather than inferring.

---

## TL;DR (from the abstracts)

| Paper | Headline (as stated by the authors) |
|---|---|
| **K1.5** (Jan 2025) | An RL-trained multimodal LLM for reasoning; "long context scaling and improved policy optimization methods are key ingredients"; explicitly *does not* rely on MCTS, value functions, or process reward models. Reports matching OpenAI o1 (e.g. 77.5 AIME, 96.2 MATH-500). Also introduces **long2short** methods that distill long-CoT capability into short-CoT models. |
| **K2** (Jul 2025) | A **1T-total / 32B-active MoE**. Proposes the **MuonClip optimizer** (Muon + a "QK-clip" technique) to address training instability; pretrained on **15.5T tokens with zero loss spike**. Post-training includes a large-scale agentic data synthesis pipeline + joint RL. Strong on agentic/SWE benchmarks (65.8 SWE-Bench Verified). |
| **Kimi Linear** (Oct 2025) | A hybrid linear-attention architecture whose core is **Kimi Delta Attention (KDA)** — extends Gated DeltaNet with finer-grained gating. The paper reports KDA+MLA hybrid *outperforms full MLA* under identical training recipe, with **75% KV-cache reduction** and **up to 6× decoding throughput at 1M context**. 3B active / 48B total. |
| **K2.5** (Feb 2026) | A multimodal agentic model emphasizing **joint text-vision optimization** (joint pretraining, "zero-vision SFT", joint text-vision RL). Introduces **Agent Swarm**, a self-directed parallel agent orchestration framework; reports up to 4.5× latency reduction over single-agent baselines. |
| **K3** (Jul 2026) | A **2.8T-total / 104B-active** native-vision MoE with 1M context. Built on **KDA + Attention Residuals**, plus **Stable LatentMoE** (16 of 896 routed experts active) and **SiTU-GLU**; reports **~2.5× scaling efficiency over K2**. Post-training uses RL across general/agentic/coding domains and multiple reasoning-effort levels. Benchmark claim: frontier-level, trailing only Claude Fable 5 and GPT-5.6 Sol in its suite. |
| **K3.1 Pro** (late 2026) | Post-trained from K3 with **large-scale joint RL across hundreds of domains**; same 2.8T/104B, 1M context. Architectural delta: **replaces K3's 24 full-attention Gated MLA layers with 24 Gated DSA layers** for cheaper long-context modeling; 69 KDA + 24 Gated DSA. *(Model-card sourced.)* |

## The Kimi lineage / evolution path

```
K1.5 (Jan 2025) ── RL scaling for reasoning (no MCTS/value/PRM), long2short
   │
   ├── K2 (Jul 2025) ── 1T MoE, MuonClip+QK-clip optimizer, agentic data synth + joint RL
   │      │
   │      └── K2.5 (Feb 2026) ── joint text-vision, Agent Swarm orchestration
   │
   ├── Kimi Linear (Oct 2025) ── KDA linear attention + MLA hybrid (efficiency track)
   │      │
   │      └── K3 (Jul 2026) ── 2.8T/104B, KDA + AttnRes + Stable LatentMoE, 1M ctx
   │             │
   │             └── K3.1 Pro (late 2026) ── Gated DSA replaces Gated MLA; joint RL over hundreds of domains
```

Three tracks now: the **scale/agentic track** (K2 → K2.5), the **efficiency/attention track**
(Kimi Linear), and their **convergence in K3/K3.1 Pro** — KDA from the efficiency track, MLA
(from DeepSeek) replaced by sparse DSA in K3.1, and the scale/agentic data + RL stack from K2/K2.5.
This is the clearest example in the curriculum of a lab's separate research lines being merged
into one flagship.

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

---

## Kimi K3 — 2.8T MoE, KDA + Attention Residuals + Stable LatentMoE

> **Source.** Abstract and full PDF of [2607.24653](https://arxiv.org/abs/2607.24653), read in
> full (arXiv API verified; v2, 27 Jul 2026). Benchmark numbers below are **lab-reported**.

### What it accomplished (per the abstract)

- A **2.8T-parameter MoE with 104B activated parameters**, native vision, and a **1M-token
  context window**.
- Built on **Kimi Delta Attention (KDA)** and **Attention Residuals (AttnRes)**, "which improve
  information flow across sequence length and model depth."
- **Stable LatentMoE** "effectively activates 16 of 896 routed experts per token."
- Together with refined data/training recipes, these yield **~2.5× overall scaling efficiency
  over Kimi K2**.
- Post-training is "reinforcement learning across general, agentic, and coding domains and
  multiple reasoning-effort levels," enabling compositional generalization and long-horizon
  execution.
- At 2.8T, the report highlights infrastructure: algorithm–system co-design for KDA, balanced
  expert-parallel training with memory management, **million-token agentic RL with persistent
  rollout and sandbox states**, and deployment innovations.
- Evaluation claim: frontier-level across coding, agentic, knowledge, reasoning, and vision;
  overall it still trails **Claude Fable 5** and **GPT-5.6 Sol**, but consistently beats the other
  open and proprietary models in the report's suite. Weights are released.

### Architecture (per the PDF)

The backbone is **93 layers (1 dense)** with hidden size **7,168**, **96 attention heads**, vocab
**160K**, and **1M training context**. The block pattern is:

```
3 × (KDA → Stable LatentMoE) → 1 × (Gated MLA → Stable LatentMoE)
```

repeated through the backbone, with one extra Gated MLA layer at the end so the final layer is
always global attention. That gives **69 KDA + 24 Gated MLA layers**.

Four components carry the architectural argument:

1. **KDA (sequence axis).** KDA extends the delta-rule recurrence with a **channel-wise forget
   gate**. K3 changes the decay parameterization from Kimi Linear's unbounded negative-Softplus
   to a **lower-bounded scaled sigmoid**,
   `g_t = g_min · Sigmoid(e^A z_t)` with `g_min = -5`, so every retention factor is `> e^-5` and
   the cumulative 16-token decay stays within BF16 range. The practical payoff: both diagonal and
   off-diagonal tiles can use dense Tensor Core matmuls, eliminating the position-pair diagonal
   path. K3 also uses a **full-rank, input-dependent output gate** and `ShortConv + Swish +
   L2Norm` projections.
2. **Gated MLA (global axis).** The periodic global-attention layers keep DeepSeek's MLA
   low-rank KV cache, but K3 applies **NoPE** to all MLA layers — no explicit positional encoding,
   because the intervening KDA layers provide position-sensitive mixing. This avoids retuning a
   RoPE base / YaRN when extending context. MLA also gets a full-rank channel-wise output gate,
   and attention output is kept in **FP32 during training** to avoid biased rounding.
3. **Attention Residuals (depth axis).** Instead of a single residual stream, each layer uses a
   learned **pseudo-query** to attention-weight the outputs of the embedding and preceding layers.
   The full form is `O(L²d)`; K3 uses **Block AttnRes** (8 blocks × 12 layers, 9 blocks counting
   the embedding), reducing memory/communication from `O(Ld)` to `O(Nd)` while retaining most of
   the benefit.
4. **Stable LatentMoE (width axis).** Routed experts operate in a **3,584-dimensional latent
   space** (half the model width), while **2 shared experts** keep full width. Three changes make
   16-of-896 routing stable: **RMSNorm before the up-projection**, **SiTU-GLU** (a bounded
   `β·tanh(x/β)` soft-cap on both GLU branches; `β1=4` gate, `β2=25` up), and **Quantile
   Balancing** — set each expert's routing bias from the `1−k/n` quantile of its score margins,
   estimated from a histogram so it can be computed with one all-reduce over the global batch.

Two further details matter:

- **Per-Head Muon.** K3 keeps Muon but orthogonalizes each attention head's Q/K/V momentum block
  separately, equalizing update scale across heads and slightly reducing optimizer overhead.
- **MoonViT-V2.** A **27-layer, ~0.4B** vision transformer trained **from scratch with
  next-token prediction**, not initialized from SigLIP. The report says the from-scratch encoder
  has lower, less spiky gradient norms and matches the SigLIP-initialized baseline on vision
  evaluations. Images and videos share parameters; a **2×2 pixel shuffle** cuts visual tokens 4×,
  supporting up to 3584×3584 inputs inside the 1M context.

### Pre-training and post-training

- **Data:** four text domains (web, code, math, knowledge) plus a large vision corpus including
  captions, interleaved documents, OCR, video, and programmatic visual data (SVG, 3D, webpages,
  games, CAD). Knowledge/math corpora are rephrased with fidelity verification.
- **Context curriculum:** **8K → 64K** during pre-training, then **256K → 1M** during a cooldown
  phase, concentrating expensive long-sequence compute in a small fraction of the budget.
- **Scaling law:** K3 re-tunes batch size, learning rate, tokens-per-parameter, and model shape;
  the fitted curves show **~2.5× scaling efficiency over K2**. The report also finds **cosine
  decay beats WSD** when each schedule gets its own hyperparameter search.
- **Post-training:** SFT cold start → RL across **3 domains × 3 reasoning-effort levels
  {low, high, max} = 9 experts** → **MOPD** consolidates them into one model. Key mechanisms:
  partial rollouts with a completion fraction `λ` and resumable sandboxes; per-problem token
  budgets (`τ·b0(x)`) for effort control; an **Agentic Generative Reward Model** with rubric
  scoring; and EAGLE-3-style speculative decoding fine-tuned from the pretrained MTP layer.
- **Deployment-aware QAT:** MoE expert weights in **MXFP4**, activations in **MXFP8**, with all
  non-expert components in higher precision; QAT runs through both SFT and RL so rollout and
  training share the same quantization scheme.

### Where K3 sits in the curriculum

K3 is the **convergence point of Moonshot's separate research lines**:

```
Kimi Linear's KDA (linear attention)
        +
DeepSeek's MLA (adopted in K2/K2.5)
        +
K2/K2.5's agentic data + RL stack
        ↓
K3: KDA + AttnRes + Stable LatentMoE at 2.8T
```

It is also the largest open model in this curriculum to combine **linear attention for the bulk
of layers with periodic global attention** — the same "mostly cheap + periodic exact" template as
MiniMax-01/M4, Nemotron-H, Qwen4, and Kimi Linear itself. K3's distinctive additions are
**AttnRes** (depth-axis attention) and **Stable LatentMoE** (width-axis sparsity with quantile
balancing).

---

## Kimi K3.1 Pro — Gated DSA + joint RL over hundreds of domains

> **Source.** [Kimi K3.1 Pro model card](https://huggingface.co/moonshotai/Kimi-K3.1-Pro), read
> in full. **No K3.1 Pro paper is linked**; all K3.1-specific claims are **lab-reported, not
> paper-verified**. Benchmark numbers below are transcribed from the card's tables at
> `reasoning_effort="max"`.

### What it is (per the model card)

- An **open-weight, natively multimodal agentic model**, "our most capable 3T-class model to
  date."
- **Post-trained from Kimi K3** with **large-scale joint reinforcement learning across hundreds
  of downstream domains**; first model in the K3.1 series.
- Same **2.8T total / 104B active** MoE, **93 layers (1 dense)**, **1,048,576-token context**.
- Claims "substantial improvements in coding, 3D creation, financial research, factual accuracy,
  and other agentic capabilities."

### The architectural delta vs K3

The card's footnote is the key change:

> "Compared with Kimi K3, we replace the full-attention **Gated MLA** layers with **Gated
> DeepSeek Sparse Attention (Gated DSA)** layers for more efficient long-context modeling."

So K3.1 Pro keeps K3's KDA stack but swaps the **24 global-attention layers** from dense Gated MLA
to **sparse Gated DSA**:

| Aspect | **Kimi K3** | **Kimi K3.1 Pro** |
|---|---|---|
| Total / active | 2.8T / 104B | **2.8T / 104B** |
| Layers | 93 (1 dense) | **93 (1 dense)** |
| Attention composition | **69 KDA + 24 Gated MLA** | **69 KDA + 24 Gated DSA** |
| Global attention | dense MLA, NoPE, full-rank gate | **Gated DSA** (sparse selection) |
| DSA indexer | — | **32 heads, head dim 128, Top-K 2048** |
| MoE | Stable LatentMoE, 896 experts, 16 active + 2 shared | same (latent 3584, expert 3072) |
| Activation | SiTU-GLU | **SiTU-GLU** |
| Vision | MoonViT-V2 | **MoonViT-V2 (401M)** |
| Quantization | MXFP4 weights / MXFP8 activations QAT | same |
| Context | 1M | **1M** |
| Reasoning control | low / high / max | **low / high / max (default max)** |

This is a direct **cross-lab adoption**: Moonshot replaces its own dense global-attention layers
with DeepSeek's sparse attention (DSA), the same design GLM-5 adopted from DeepSeek-V3.2. The
2026 pattern is now explicit — **sparse global attention is becoming the default periodic layer**
in hybrid stacks.

### Selected benchmark results (per the model card, max effort)

The card reports K3.1 Pro against Claude Fable 5.1, GPT-6 Astra, Claude Opus 5.5,
DeepSeek-V4.1-Flash-1017, and GLM-5.3. Selected rows:

| Benchmark | K3.1 Pro | Best comparison shown |
|---|---:|---:|
| Terminal-Bench 4.0 | **65.7** | Opus 5.5 66.4; Fable 5.1 57.9; GPT-6 Astra 58.2 |
| SWE Marathon v1.1 | **51.7** | Opus 5.5 46.3; Fable 5.1 45.6; GPT-6 Astra 42.5 |
| DeepSWE v1.1 | **75.5** | DeepSeek-V4.1 77.0; Opus 5.5 74.2; GPT-6 Astra 74.1 |
| HLE-Full w/ tools | **70.0** | Opus 5.5 67.7; Fable 5.1 65.6; GPT-6 Astra 57.2 |
| BrowseComp | **92.1** | GPT-6 Astra 91.5; Opus 5.5 90.8 |
| BenchCAD w/o tools | **72.8** | Opus 5.5 73.0; Fable 5.1 60.6 |
| MMMU-Pro w/ python | **90.0** | Opus 5.5 89.8; Fable 5.1 88.4 |

**Read these cautiously.** The card's footnotes state that harnesses, sources, and judge models
differ across rows (some scores come from official leaderboards, some from release blogs, some
from internal evaluation on H20 rather than H100). This is a vendor comparison table, not a
controlled third-party benchmark.

### Where it sits

K3.1 Pro is the **post-training-heavy** counterpart to K3's architecture-heavy release:

- **Architecture:** K3 introduced KDA + AttnRes + Stable LatentMoE at 2.8T.
- **K3.1 Pro:** keeps that backbone, swaps Gated MLA → **Gated DSA**, and spends the release on
  **joint RL across hundreds of domains** plus agentic/coding/3D/finance improvements.
- **Reasoning control:** `low` / `high` / `max` (default `max`), the same effort-control pattern
  as MiniMax-M4 (five levels), Qwen4 (four), and DeepSeek (controllable reasoning effort).

The K3 → K3.1 Pro pair is a clean illustration of the 2026 split between **architecture scaling**
(new attention/memory mechanisms) and **post-training scaling** (RL over many domains and effort
levels), with the same base weights family.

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
  foundation — and then **converging in K3/K3.1 Pro**.
- **K3 is the first open 2.8T-class model in this curriculum**, and it introduces two
  depth/width-axis ideas that are not just attention tweaks: **Attention Residuals** (attention
  over preceding layer outputs, not a single residual stream) and **Stable LatentMoE** (latent
  routed experts + SiTU-GLU + Quantile Balancing at 16-of-896 sparsity).
- **K3.1 Pro is a clean cross-lab adoption story**: Moonshot replaces its own dense Gated MLA
  global layers with **DeepSeek's Gated DSA**, the same sparse-attention direction GLM-5 took.
  Two independent labs adopting DeepSeek sparse attention in 2026 is strong evidence it is
  becoming the default periodic layer in hybrid stacks.

## Reproduction / verification notes

- All five papers are **open-access on arXiv** and the released models ship **open weights**
  (K2 base+post-trained, Kimi Linear checkpoints, K2.5 post-trained, K3 full weights). The K3.1
  Pro card describes an **open-weight** model under the `kimi-k3.1-pro` license; verify the
  license terms before commercial use.
- **K3** is paper-grounded: the architecture and ~2.5× scaling-efficiency claim are from the
  technical report. The efficiency claim is a fitted scaling-law result, not an independent
  reproduction. The benchmark comparison (trailing Fable 5 / GPT-5.6 Sol, beating the rest) is
  lab-reported on the report's own suite.
- **K3.1 Pro is model-card-sourced only.** Its architecture table is explicit, but its benchmark
  table mixes official leaderboard numbers, release-blog numbers, and internal runs on different
  hardware (the card's own footnotes say so). Treat cross-model rankings as vendor-reported, not
  controlled.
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
