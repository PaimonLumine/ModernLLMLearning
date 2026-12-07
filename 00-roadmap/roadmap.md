# The Roadmap — A Dependency-Ordered Path Through Modern LLMs

This roadmap orders every paper in the curriculum so that **each concept is taught only after the
concepts it depends on**. Read it as a directed graph: if you hit a term you don't recognize, jump
to its source module (linked) and come back.

The four phases are roughly: **(1) learn the substrate → (2) learn the components modern models
swap in → (3) see how each lab assembles them → (4) learn how the assembly is trained & aligned.**

A `⭐` marks the non-negotiable core; everything else is depth you can sample.

---

## Phase 1 — Foundations (the substrate every paper assumes you know)

| # | Module | Paper | ArXiv | Why it's here |
|---|---|---|---|---|
| 1.0 ⭐ | [Transformer anatomy](../01-foundations/02-transformer-anatomy/) | *(our walkthrough)* | — | The reference architecture. We define *encoder/decoder blocks, residual streams, attention head, KV cache, pre/post-LN* here so later modules can just say "the usual Transformer block" and mean something precise. |
| 1.1 ⭐ | [Attention Is All You Need](../01-foundations/01-attention-is-all-you-need/) | Vaswani et al. 2017 | [1706.03762](https://arxiv.org/abs/1706.03762) | The seed. Scaled dot-product attention, multi-head attention, sinusoidal PE, the encoder–decoder Transformer. |
| 1.2 | [BERT](../01-foundations/03-bert/) | Devlin et al. 2018 | [1810.04805](https://arxiv.org/abs/1810.04805) | Establishes the **encoder-only / bidirectional / MLM** branch and the pretrain-then-finetune paradigm. |
| 1.3 ⭐ | [GPT family](../01-foundations/04-gpt-family/) | Radford 2018/19; Brown et al. 2020 | [1801.1017](https://arxiv.org/abs/1801.1017), [2005.14165](https://arxiv.org/abs/2005.14165) | Establishes the **decoder-only / autoregressive / next-token** branch that *every* modern LLM descends from. GPT-3 introduces in-context learning & few-shot prompting. |
| 1.4 | [T5](../01-foundations/05-t5/) | Raffel et al. 2019 | [1910.10683](https://arxiv.org/abs/1910.10683) | The **encoder–decoder / text-to-text** framing — still relevant for understanding some MoE designs and Google's lineage. |

> **Checkpoint after Phase 1:** you should be able to draw a decoder-only Transformer block from
> memory and explain *why autoregressive decoding needs a KV cache*.

---

## Phase 2 — Architecture Innovations (the component menu)

These are the building blocks. Modern flagship models are best understood as **a decoder-only
Transformer where each default component has been swapped for one of these**. Modules are ordered
so that prerequisites come first.

| # | Module | Paper(s) | ArXiv | Prereq |
|---|---|---|---|---|
| 2.1 ⭐ | [Normalization](../02-architecture-innovations/02-normalization/) | LayerNorm (Ba 2016); Pre-LN (Xiong 2020); RMSNorm (Zhang 2019); DeepNorm (Wang 2022) | [1607.06450](https://arxiv.org/abs/1607.06450), [2002.04745](https://arxiv.org/abs/2002.04745), [1910.07467](https://arxiv.org/abs/1910.07467), [2203.00555](https://arxiv.org/abs/2203.00555) | 1.0 |
| 2.2 ⭐ | [Activation functions](../02-architecture-innovations/04-activation-functions/) | GLU Variants (Shazeer 2020) | [2002.05202](https://arxiv.org/abs/2002.05202) | 1.0 |
| 2.3 ⭐ | [Positional encoding](../02-architecture-innovations/01-positional-encoding/) | RoPE (Su et al. 2021); ALiBi (Press et al. 2021) | [2104.09864](https://arxiv.org/abs/2104.09864), [2108.12409](https://arxiv.org/abs/2108.12409) | 1.1 |
| 2.4 ⭐ | [Attention efficiency](../02-architecture-innovations/03-attention-efficiency/) | FlashAttention (Dao 2022); FlashAttention-2 (2023); MQA (Shazeer 2019); GQA (Ainslie 2023) | [2205.14135](https://arxiv.org/abs/2205.14135), [2307.08691](https://arxiv.org/abs/2307.08691), [1911.02150](https://arxiv.org/abs/1911.02150), [2305.13245](https://arxiv.org/abs/2305.13245) | 1.1 |
| 2.5 ⭐ | [Mixture of Experts](../02-architecture-innovations/05-mixture-of-experts/) | Sparse MoE (Shazeer 2017); GShard (2020); Switch Transformer (2021) | [1701.06538](https://arxiv.org/abs/1701.06538), [2006.16668](https://arxiv.org/abs/2006.16668), [2101.03961](https://arxiv.org/abs/2101.03961) | 1.0, 2.1 |
| 2.6 | [Alternative architectures](../02-architecture-innovations/06-alternative-architectures/) | Mamba (Gu & Dao 2023); linear attention | [2312.00752](https://arxiv.org/abs/2312.00752) | 1.1, 2.4 |

> **Checkpoint after Phase 2:** given a 2025 model card that says "decoder-only, RMSNorm,
> SwiGLU, RoPE, GQA, grouped-query + shared expert MoE, MTP head" you should know exactly which
> module each term comes from and what it buys you.

---

## Phase 3 — Lab Architectures (the assembly)

Now we watch each lab *assemble* the Phase-2 components into a flagship. Read the labs in this
order: DeepSeek first (it introduced the most-copied 2024 trick — MLA), then the rest.

| # | Module | Headline paper(s) | ArXiv | Key innovation to learn |
|---|---|---|---|---|
| 3.1 ⭐ | [DeepSeek](../03-lab-architectures/02-deepseek/) | V2 (2024), V3 (2024), R1 (2025), V3.2 (2025), V4 (2026), V4.1-Flash (2026) | [2405.04434](https://arxiv.org/abs/2405.04434), [2412.19437](https://arxiv.org/abs/2412.19437), [2501.12948](https://arxiv.org/abs/2501.12948), [2512.02556](https://arxiv.org/abs/2512.02556), [2606.19348](https://arxiv.org/abs/2606.19348), [2609.19969](https://arxiv.org/abs/2609.19969) | **MLA** (low-rank KV compression) — the biggest attention redesign since GQA; auxiliary-loss-free MoE load balancing; **multi-token prediction (MTP)**; GRPO for reasoning RL; **DSA** (sparse attention, V3.2) + scaled RL to GPT-5 level; **V4** hybrid CSA+HCA attention + mHC + Muon optimizer, 1M context at 10% of V3.2 KV cache; **V4.1-Flash** CED (8B prefill / 16B decode) + CSA2 cross-layer reuse + FP4 KV + SWA Bounded Replay, 890 B/token global KV. |
| 3.2 ⭐ | [Google](../03-lab-architectures/01-google/) | PaLM (2022); Chinchilla (2022); Gemini (2023) | [2204.02311](https://arxiv.org/abs/2204.02311), [2203.15556](https://arxiv.org/abs/2203.15556), [2312.11805](https://arxiv.org/abs/2312.11805) | Chinchilla scaling law (compute-optimal training); PaLM's parallel computation in the FFN; Gemini's native multimodality & long context. |
| 3.3 | [Qwen](../03-lab-architectures/04-qwen/) | Qwen, Qwen2, Qwen2.5, Qwen3, Qwen4 | [2309.16609](https://arxiv.org/abs/2309.16609), [2407.10671](https://arxiv.org/abs/2407.10671), [2505.09388](https://arxiv.org/abs/2505.09388) | Clean decoder-only recipe; dense + MoE variants; SwiGLU+RMSNorm+RoPE+GQA stack; long-context via YaRN; **Qwen3's unified thinking/non-thinking mode + thinking budget**; **Qwen4** hybrid Gated DeltaNet (linear) + Qwen Sparse Attention, 256-expert MoE, 20B n-gram embedding, native 1M context at 3B active. *(Qwen4 is model-card sourced, not paper-verified.)* |
| 3.4 | [NVIDIA](../03-lab-architectures/03-nvidia/) | Nemotron-4 340B (2024); Nemotron-H (2025); Llama-Nemotron (2025); NV-Embed (2024) | [2406.11704](https://arxiv.org/abs/2406.11704), [2504.03624](https://arxiv.org/abs/2504.03624), [2505.00949](https://arxiv.org/abs/2505.00949), [2405.17428](https://arxiv.org/abs/2405.17428) | System-level data curation (SFT/Reward model/AI feedback); **Nemotron-H** Mamba-Transformer hybrid + depth-up-scaling; efficient-reasoning distillation. |
| 3.5 ⭐ | [MiniMax](../03-lab-architectures/05-minimax/) | MiniMax-01 (2025), MiniMax-M3 (2026), MiniMax-M4 (2026) | [2501.08313](https://arxiv.org/abs/2501.08313), [2606.13392](https://arxiv.org/abs/2606.13392), *(M4: PDF-only)* | **MiniMax-01**: Lightning Attention (linear-attention) hybrid — the first production-scale linear-attention LLM. **MiniMax-M3**: pivots to **MSA** (MiniMax Sparse Attention) — blockwise sparse softmax with an Index Branch selecting top-k KV blocks per GQA group; 28.4× compute reduction at 1M context. **MiniMax-M4**: MSA2 (shared-KV MQA, 16-token blocks, compressed indexer, lookahead) + MFlashKV SSD offload + 28-expert RL → MOPD, 2.74T/66B active. *(Technical report PDF, no arXiv ID.)* |
| 3.6 | [GLM](../03-lab-architectures/06-glm/) | ChatGLM, GLM-4, GLM-4.5, GLM-5 | [2406.12793](https://arxiv.org/abs/2406.12793), [2508.06471](https://arxiv.org/abs/2508.06471), [2602.15763](https://arxiv.org/abs/2602.15763) | Autoregressive blank-filling objective; GLM-4.5's MoE + hybrid reasoning (thinking/direct) + RL post-training — the ARC convergence. **GLM-5 adopts DSA** (from DeepSeek-V3.2) + asynchronous RL infrastructure + agent RL algorithms. *(No GLM-5.2 paper exists on arXiv as of June 2026 — documented in module 3.6.)* |
| 3.7 ⭐ | [Moonshot / Kimi](../03-lab-architectures/07-moonshot/) | Kimi K1.5, K2, Kimi Linear, K2.5, K3, K3.1 Pro | [2501.12599](https://arxiv.org/abs/2501.12599), [2507.20534](https://arxiv.org/abs/2507.20534), [2510.26692](https://arxiv.org/abs/2510.26692), [2602.02276](https://arxiv.org/abs/2602.02276), [2607.24653](https://arxiv.org/abs/2607.24653) | **K1.5** minimalist RL for reasoning (concurrent with R1); **K2** MuonClip/QK-clip optimizer + agentic RL; **Kimi Linear** KDA linear attention (claims to *outperform* full attention) hybridized with MLA; **K2.5** joint text-vision + Agent Swarm; **K3** 2.8T/104B with KDA + **Attention Residuals** + **Stable LatentMoE** (16/896 experts), ~2.5× scaling efficiency over K2; **K3.1 Pro** replaces Gated MLA with **Gated DSA** and adds joint RL over hundreds of domains. *(K3.1 Pro is model-card sourced.)* |

> **New in this revision:** DeepSeek-V4.1-Flash (★CED + CSA2 + FP4 KV + SWA Bounded Replay),
> Qwen4 (★hybrid Gated DeltaNet + Qwen Sparse Attention + n-gram embedding; *model-card
> sourced*), MiniMax-M4 (★MSA2 + MFlashKV + 28-expert RL → MOPD; *technical-report PDF*), and
> Kimi K3/K3.1 Pro (★KDA + AttnRes + Stable LatentMoE; ★Gated DSA; K3.1 Pro is *model-card
> sourced*) sections added. Earlier revisions added Moonshot/Kimi (3.7), DeepSeek-V3.2 (★DSA), Qwen3
> (★unified thinking mode), and GLM-4.5 (★hybrid reasoning). See
> [`lab-evolution-paths.md`](./lab-evolution-paths.md) for the cross-lab lineage map with
> innovations marked, and [`../assets/interactive-graph.html`](../assets/interactive-graph.html)
> for the interactive knowledge graph.
>
> **Checkpoint after Phase 3:** you should be able to fill a comparison table (architecture,
> attention, PE, norm, activation, MoE strategy, context length, training objective, reasoning
> mode) across all seven labs and spot the convergences: **hybrid attention** (MiniMax/NVIDIA/
> Kimi/GLM), **unified thinking-mode** (Qwen/NVIDIA/GLM), **agentic-RL post-training**
> (DeepSeek-V3.2/Kimi/GLM), **MoE flagships** (all).

---

## Phase 4 — Training & Alignment (how the assembly is made)

| # | Module | Paper(s) | ArXiv | Prereq |
|---|---|---|---|---|
| 4.1 ⭐ | [Scaling laws](../04-training-and-alignment/01-scaling-laws/) | Kaplan (2020); Chinchilla (2022) | [2001.08361](https://arxiv.org/abs/2001.08361), [2203.15556](https://arxiv.org/abs/2203.15556) | 1.3 |
| 4.2 | [Pretraining](../04-training-and-alignment/02-pretraining/) | tokenization (BPE/SentencePiece), data mixing, curricula, MTP | various | 4.1 |
| 4.3 ⭐ | [Alignment](../04-training-and-alignment/03-alignment/) | InstructGPT/RLHF (2022); Constitutional AI (2022); DPO (2023); RLAIF | [2203.02155](https://arxiv.org/abs/2203.02155), [2212.08073](https://arxiv.org/abs/2212.08073), [2305.18290](https://arxiv.org/abs/2305.18290) | 1.3 |
| 4.4 ⭐ | [Reasoning](../04-training-and-alignment/04-reasoning/) | Chain-of-Thought (2022); Self-Consistency; DeepSeek-R1 (2025) | [2201.11903](https://arxiv.org/abs/2201.11903), [2501.12948](https://arxiv.org/abs/2501.12948) | 4.3, 3.1 |

> **Checkpoint after Phase 4:** explain why Chinchilla's "20 tokens per parameter" rule was
> *abandoned* by 2024, what DPO replaces in RLHF, and how R1 turns a base model into a reasoner
> *without* a human-labeled CoT corpus.

---

## Phase 5 — Inference & Serving (how models become services)

The models built in Phases 1–4 are just weights until they're served. This phase covers the
serving stack that turns them into high-throughput, low-latency services. Phase 2 reduces the
KV-cache *size* (GQA, MLA, MSA); Phase 5 reduces the *cost of using it*.

| # | Module | Paper(s) | ArXiv | Bottleneck attacked |
|---|---|---|---|---|
| 5.1 ⭐ | [vLLM / PagedAttention](../05-inference-and-serving/01-vllm-pagedattention/) | Kwon et al. 2023 | [2309.06180](https://arxiv.org/abs/2309.06180) | KV-cache memory waste (fragmentation) → OS-paging analogy, 2–4× throughput |
| 5.2 ⭐ | [SGLang / RadixAttention](../05-inference-and-serving/02-sglang-radixattention/) | Zheng et al. 2023 | [2312.07104](https://arxiv.org/abs/2312.07104) | Redundant prefix recomputation → KV cache as shared radix tree, up to 6.4× throughput |
| 5.3 | [Scheduling: chunked prefill & disaggregation](../05-inference-and-serving/03-scheduling-chunked-prefill/) | SARATHI (Agrawal 2023), DistServe (Zhong 2024) | [2308.16369](https://arxiv.org/abs/2308.16369), [2401.09670](https://arxiv.org/abs/2401.09670) | Compute underutilization (decode is memory-bound) → piggyback decodes on prefill, or disaggregate phases |
| 5.4 | [Speculative decoding](../05-inference-and-serving/04-speculative-decoding/) | Medusa (Cai 2024), EAGLE (Li 2024), DSpark (Cheng 2026) | [2401.10774](https://arxiv.org/abs/2401.10774), [2401.15077](https://arxiv.org/abs/2401.15077), *(PDF-only)* | Sequential latency (1 token/pass) → predict k tokens, verify in one pass, 2.2–3.6× speedup. **DSpark** (2026): semi-autoregressive drafter (parallel backbone + light sequential head) + confidence-scheduled, load-aware verification; 60–85% per-user speedup in DeepSeek-V4 production |
| 5.5 | [Attention kernels for serving](../05-inference-and-serving/05-attention-kernels/) | FlashInfer (Ye 2025) | [2501.01005](https://arxiv.org/abs/2501.01005) | Kernel can't handle paged/sparse/dynamic KV → JIT-compiled composable block-sparse kernels |

> **Checkpoint after Phase 5:** explain the four serving bottlenecks (memory waste, compute
> underutilization, redundant computation, sequential latency) and which technique fixes each;
> describe how vLLM and SGLang compose PagedAttention + scheduling + RadixAttention + FlashInfer
> into a serving stack; and connect MTP (3.1) to speculative decoding (5.4) as the
> architecture→serving link — including how **DSpark** (2026) turns MTP's training-time idea into a
> production serving layer (the DeepSeek-V4 drafter) with load-aware, lossless verification.

### The frameworks (which techniques each composes)

| Framework | Key techniques |
|---|---|
| **vLLM** | PagedAttention + continuous batching + chunked prefill + FlashAttention/FlashInfer |
| **SGLang** | RadixAttention + frontend DSL + chunked prefill + FlashInfer |
| **TensorRT-LLM** (NVIDIA) | fused kernels + in-flight batching + FP8/INT4 quantization (no single paper) |
| **TGI** (HuggingFace) | continuous batching + FlashAttention |

---

## Suggested 4-week pace

| Week | Modules | Output |
|---|---|---|
| 1 | 1.0–1.3, 2.1–2.2 | Can draw & annotate a modern Transformer block |
| 2 | 2.3–2.6 | Can justify every default-component swap (RoPE/RMSNorm/SwiGLU/GQA/MoE) |
| 3 | 3.1–3.6 | Can fill the six-lab comparison table from memory |
| 4 | 4.1–4.4 | Can describe the full train→align→reason pipeline end to end |

## Glossary & index

Cross-cutting terms (MLA, MTP, GRPO, YaRN, MQA/GQA, etc.) are defined in place at first use and
collected in [`assets/glossary.md`](../assets/glossary.md). Diagrams are collected in
[`assets/svg/`](../assets/svg/).
