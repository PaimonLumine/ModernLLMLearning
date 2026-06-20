# Lab Evolution Paths & Innovation Map

> Companion to [`lab-lineage.svg`](../assets/svg/lab-lineage.svg). This document traces each
> lab's model lineage (which model begat which), marks the **headline innovation ★** each
> introduced, and — most importantly — draws the **cross-lab adoption arrows**: which ideas
> spread from one lab to the others. The latter is the real story of 2024–2026.

Open the SVG in a browser for the visual map; this document is the annotated legend.

![lineage map](../assets/svg/lab-lineage.svg)

---

## Per-lab evolution paths (with innovations marked ★)

### Google
```
Transformer (2017, ★scaled dot-product + multi-head attention)
  → T5 (2019, span-corruption text-to-text) / BERT lineage (2018, ★MLM)
  → PaLM (2022, ★parallel FFN computation, 540B via Pathways)
  → Chinchilla (2022, ★compute-optimal ~20 tokens/param law)
  → Gemini 1.0/1.5 (2023, ★native multimodality, 1M context)
```
Google's role is mostly **foundational** (Transformer, Chinchilla) and **systems-level**
(Pathways, long-context infra). Its architectural innovations are early; its 2024+ contributions
are more about multimodality and scale than block-level novelty.

### DeepSeek
```
DeepSeek-V2 (2024, ★MLA — low-rank KV compression)
  → DeepSeek-V3 (2024, ★aux-loss-free MoE balancing + MTP)
  → DeepSeek-R1 (2025, ★GRPO RL → emergent reasoning, no human CoT)
  → DeepSeek-V3.2 (2025, ★DSA sparse attention + scaled RL to GPT-5 level)
  → DeepSeek-V4 (2026, ★hybrid CSA+HCA attention + mHC + Muon; 1M ctx at 10% of V3.2 KV cache)
```
DeepSeek is the **most-copied lab of 2024–2026**. Three of its innovations (MLA, aux-loss-free
MoE, MTP) define the open-flagship template; R1 reset the reasoning-training field; DSA (V3.2)
is its own next attention step beyond MLA and is **adopted by GLM-5** (see cross-lab arrows);
V4 extends the attention line to CSA+HCA (hybrid sparse/compressed) and adopts the Muon optimizer.

### Qwen (Alibaba)
```
Qwen (2023, dense decoder-only, multilingual)
  → Qwen2 / 2.5 (2024, GQA + MoE variant, YaRN long context)
  → Qwen3 (2025, ★unified thinking/non-thinking mode + ★thinking budget)
```
Qwen is the **consensus-stack reference** (it uses the off-the-shelf Phase-2 components). Its
distinctive 2025 contribution is the *unified-mode* reasoning serving pattern and the explicit
thinking-budget control.

### NVIDIA
```
Nemotron-4 340B (2024, ★synthetic-data alignment pipeline)
  → Nemotron-H (2025, ★Mamba-Transformer hybrid + depth-up-scaling)
  → Llama-Nemotron (2025, reasoning-mode toggle, distilled)
NV-Embed (2024, decoder-as-encoder for embeddings)
```
NVIDIA's architectural bet is the **hybrid** (Nemotron-H, Mamba+attention); its alignment bet is
**fully-open synthetic data** (Nemotron-4's reward/SFT models are also released).

### MiniMax
```
MiniMax-01 (2025, ★Lightning Attention — linear-attention + softmax hybrid, 1M+ ctx)
  → MiniMax-M3 (2026, ★MSA — blockwise sparse softmax attention; pivot from linear→sparse)
```
Two flagship generations, **two different efficient-attention mechanisms**. MiniMax-01 bet on
linear attention; M3 pivoted to blockwise sparse softmax (MSA: an Index Branch selects top-k KV
blocks per GQA group, a Main Branch attends exactly to them). The within-lab pivot from linear
to sparse is the clearest evidence of the 2026 shift.

### GLM (Zhipu AI / Tsinghua)
```
GLM / GLM-130B (2021–22, ★autoregressive blank-filling objective)
  → ChatGLM (2022–23, converges to decoder-only + CLM)
  → GLM-4 (2024, dense + MoE, multimodal)
  → GLM-4.5 (2025, ★hybrid reasoning thinking/direct, MoE 355B/32B, 23T tokens, RL post-train)
  → GLM-5 (2026, ★adopts DSA from DeepSeek + ★asynchronous RL infrastructure + agent RL algorithms)
```
GLM's early distinctive contribution (blank-filling) was abandoned for CLM; its 2025 contribution
is the **hybrid-reasoning + ARC** post-training convergence; GLM-5's most notable architectural
fact is **adopting DeepSeek's DSA** (a direct cross-lab attention adoption) plus asynchronous
agent-RL infrastructure. **No GLM-5.2 paper exists on arXiv** as of June 2026 (documented in
module 3.6).

### Moonshot / Kimi (NEW in this revision)
```
Kimi K1.5 (2025, ★RL scaling for reasoning, no MCTS/value/PRM, long2short)
  ├─ scale/agentic track ─→ Kimi K2 (2025, ★MuonClip optimizer + QK-clip, 1T/32B MoE, agentic RL)
  │                            └→ Kimi K2.5 (2026, ★joint text-vision + Agent Swarm)
  └─ efficiency track ────→ Kimi Linear (2025, ★KDA linear attention + MLA hybrid)
```
Two tracks from the K1.5 reasoning foundation: scale+agentic (K2→K2.5) and efficiency (Kimi
Linear). K2's **MuonClip** is the only optimizer-level innovation in the curriculum; Kimi
Linear's **KDA** is the strongest "linear attention beats full attention" claim.

---

## Cross-lab idea-adoption arrows (the real story)

The SVG's red/blue dashed arrows trace where an idea originated and which labs adopted it. These
are the *through-lines* that make the curriculum interconnected rather than seven isolated
histories:

### 1. MLA → everyone (attention efficiency)
- **Origin:** DeepSeek-V2 (2024).
- **Adopted by:** Kimi Linear (2025) explicitly hybrids KDA *with MLA*. The broader
  low-rank-KV-compression idea influenced 2025 long-context designs across labs.
- **See:** [3.1](../03-lab-architectures/02-deepseek/), [3.7](../03-lab-architectures/07-moonshot/).

### 2. Hybrid attention (linear/SSM + softmax) converges across 4 labs
- **Origin:** Mamba (2023, [2.6](../02-architecture-innovations/06-alternative-architectures/))
  established selective SSMs; Jamba (2024) first hybridized.
- **Converged on independently by:** MiniMax-01 (Lightning Attention, [3.5](../03-lab-architectures/05-minimax/)),
  Nemotron-H (Mamba+Transformer, [3.4](../03-lab-architectures/03-nvidia/)),
  Kimi Linear (KDA+MLA, [3.7](../03-lab-architectures/07-moonshot/)),
  and (partially) GLM-4.5.
- **Pattern:** "mostly-linear layers for O(T) compute + periodic softmax attention for exact
  recall." Four labs arriving here independently is the strongest signal it's the 2025
  long-context default.

### 3. Reasoning RL → unified thinking-mode (3 labs)
- **Origin:** DeepSeek-R1 (2025, GRPO) + Kimi K1.5 (2025, RL scaling) — concurrent.
- **Adopted/refined by:** Qwen3 (★unified thinking/non-thinking + thinking budget,
  [3.3](../03-lab-architectures/04-qwen/)), Llama-Nemotron (reasoning toggle,
  [3.4](../03-lab-architectures/03-nvidia/)), GLM-4.5 (hybrid reasoning,
  [3.6](../03-lab-architectures/06-glm/)).
- **Pattern:** the realization that maintaining *separate* chat and reasoning models is wasteful
  → one model with switchable reasoning depth. Three+ labs converging = 2025 default.

### 4. Agentic-data-synthesis + environment RL (post-training convergence)
- **Origin:** DeepSeek-V3.2 (2025, "large-scale agentic task synthesis pipeline").
- **Concurrent in:** Kimi K2 (2025, "large-scale agentic data synthesis pipeline and joint RL"),
  GLM-4.5 (2025, "RL post-training" + ARC focus).
- **Pattern:** post-training is moving from *preference-based alignment* (RLHF/DPO, [4.3](../04-training-and-alignment/03-alignment/))
  toward *environment-interaction RL* for agentic/tool-use capability.

### 5. Chinchilla → overtraining (training-law through-line)
- **Origin:** Chinchilla (2022, ~20 tok/param).
- **Adopted/extended by:** essentially every 2024+ lab (Llama-3 ~214 tok/param, GLM-4.5 ~65
  tok/param on 23T tokens, etc.) — the "overtrain small models for cheaper inference" turn.
- **See:** [4.1](../04-training-and-alignment/01-scaling-laws/).

### 6. MoE as the flagship FFN
- **Origin:** Sparse MoE (Shazeer 2017) → Switch (2021) → DeepSeekMoE (shared+fine-grained, 2024).
- **Adopted by:** DeepSeek-V3/V3.2/V4, Qwen2.5-MoE/Qwen3, GLM-4.5/5, Kimi K2, (Llama-4). By 2025
  essentially every flagship is MoE.
- **See:** [2.5](../02-architecture-innovations/05-mixture-of-experts/).

### 7. DSA (DeepSeek Sparse Attention) → GLM-5 (2026, NEW)
- **Origin:** DeepSeek-V3.2 (2025, ★DSA).
- **Adopted by:** **GLM-5** (2026) — per the GLM-5 abstract, it "adopts DSA to significantly
  reduce training and inference costs." This is an explicit, named cross-lab attention adoption:
  GLM uses DeepSeek's sparse-attention design rather than inventing its own.
- **See:** [3.1](../03-lab-architectures/02-deepseek/), [3.6](../03-lab-architectures/06-glm/).

### 8. Muon optimizer (2026, NEW)
- **Origin:** Kimi K2 (2025, ★MuonClip = Muon + QK-clip).
- **Adopted by:** **DeepSeek-V4** (2026) — per its abstract, V4 uses "the Muon optimizer for
  faster convergence and greater training stability." Two independent labs (Moonshot, DeepSeek)
  now using Muon-variant optimizers at flagship scale = strong evidence Muon is displacing AdamW
  for frontier training in 2026.
- **See:** [3.7](../03-lab-architectures/07-moonshot/), [3.1](../03-lab-architectures/02-deepseek/).

### 9. Blockwise sparse softmax attention for 1M context (2026, NEW)
- **Origin:** DeepSeek-V3.2 (DSA, 2025) opened the sparse-attention line; DeepSeek-V4 (CSA+HCA,
  2026) and MiniMax-M3 (MSA, 2026) extend it.
- **Converged on by:** **DeepSeek-V4** (CSA+HCA hybrid), **MiniMax-M3** (MSA — Index Branch
  selects top-k KV blocks, Main Branch attends exactly), both for routine 1M-token serving.
  Notably, MiniMax *pivoted* here from the linear-attention bet (M-01) to sparse softmax (M3).
- **Pattern:** the 2025 "linear/hybrid attention" wave (MiniMax-01, Nemotron-H, Kimi Linear) is,
  for at least some labs, giving way to a 2026 "blockwise sparse softmax" wave — keep exact
  attention where it matters, skip blocks that don't. Both approaches coexist.
- **See:** [3.1](../03-lab-architectures/02-deepseek/), [3.5](../03-lab-architectures/05-minimax/).

---

## How to use this map

1. **Pick an innovation** (a ★) and follow its adoption arrows to see how it spread.
2. **Pick a lab** and read its vertical lineage to see how its own ideas evolved.
3. **Notice the convergences** (arrows landing on multiple labs in the same year) — those are the
   ideas that became defaults. The four convergences above (hybrid attention, unified
   thinking-mode, agentic-RL post-training, MoE) are the 2025 consensus.
4. **Cross-reference** each box to its module (3.1–3.7) for the paper-grounded detail.

## Sourcing

Innovation labels (★) are taken from the **paper abstracts** (read in full) for: DeepSeek-V2/V3/
R1/V3.2, Qwen3, Nemotron-4/H, MiniMax-01, GLM-4.5, Kimi K1.5/K2/Linear/K2.5. For PaLM,
Chinchilla, Gemini, and the Phase-2 component papers, the labels are from the abstracts/PDFs as
cited in each module. Cross-lab adoption arrows are inferred from explicit cross-references in
the papers (e.g. Kimi Linear's abstract states it hybrids "KDA and Multi-Head Latent Attention
(MLA)") — where an adoption is inferred rather than stated, the module text says so.
