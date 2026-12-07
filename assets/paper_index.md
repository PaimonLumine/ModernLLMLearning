# Master Paper Index

All 43 papers mirrored in this curriculum, in roadmap order. Each row gives the ArXiv ID, the
short citation, the module that covers it, and the local path (relative to repo root). Master
copies live in `assets/papers/`; per-module copies in each `<module>/papers/`.

## Phase 1 — Foundations

| ArXiv | Paper | Module | Local path |
|---|---|---|---|
| 1706.03762 | Vaswani 2017 — Attention Is All You Need | [1.1](../01-foundations/01-attention-is-all-you-need/) | `01-foundations/01-attention-is-all-you-need/papers/vaswani2017-attention-is-all-you-need.pdf` |
| 1810.04805 | Devlin 2018 — BERT | [1.2](../01-foundations/03-bert/) | `01-foundations/03-bert/papers/devlin2018-bert.pdf` |
| 1801.1017 | Radford 2018 — GPT-1 | [1.3](../01-foundations/04-gpt-family/) | `01-foundations/04-gpt-family/papers/radford2018-gpt1-improving-language-understanding-by-generative-pretraining.pdf` |
| 2005.14165 | Brown 2020 — GPT-3 (Few-Shot Learners) | [1.3](../01-foundations/04-gpt-family/) | `01-foundations/04-gpt-family/papers/brown2020-gpt3-language-models-are-few-shot-learners.pdf` |
| 1910.10683 | Raffel 2019 — T5 | [1.4](../01-foundations/05-t5/) | `01-foundations/05-t5/papers/raffel2019-t5-exploring-the-limits-of-transfer-learning.pdf` |

## Phase 2 — Architecture Innovations

| ArXiv | Paper | Module | Local path |
|---|---|---|---|
| 1607.06450 | Ba 2016 — Layer Normalization | [2.1](../02-architecture-innovations/02-normalization/) | `02-architecture-innovations/02-normalization/papers/ba2016-layer-normalization.pdf` |
| 1910.07467 | Zhang 2019 — RMSNorm | [2.1](../02-architecture-innovations/02-normalization/) | `02-architecture-innovations/02-normalization/papers/zhang2019-root-mean-square-layer-normalization.pdf` |
| 2002.04745 | Xiong 2020 — On Layer Normalization (Pre-LN) | [2.1](../02-architecture-innovations/02-normalization/) | `02-architecture-innovations/02-normalization/papers/xiong2020-on-layer-normalization-in-the-transformer-architecture.pdf` |
| 2203.00555 | Wang 2022 — DeepNet | [2.1](../02-architecture-innovations/02-normalization/) | `02-architecture-innovations/02-normalization/papers/wang2022-deepnorm.pdf` |
| 2002.05202 | Shazeer 2020 — GLU Variants (SwiGLU) | [2.2](../02-architecture-innovations/04-activation-functions/) | `02-architecture-innovations/04-activation-functions/papers/shazeer2020-glu-variants-improve-transformer.pdf` |
| 2104.09864 | Su 2021 — RoFormer (RoPE) | [2.3](../02-architecture-innovations/01-positional-encoding/) | `02-architecture-innovations/01-positional-encoding/papers/su2021-roformer-enhanced-transformer-with-rotary-position-embedding.pdf` |
| 2108.12409 | Press 2021 — ALiBi | [2.3](../02-architecture-innovations/01-positional-encoding/) | `02-architecture-innovations/01-positional-encoding/papers/press2021-train-short-test-long-attention-with-linear-biases.pdf` |
| 2205.14135 | Dao 2022 — FlashAttention | [2.4](../02-architecture-innovations/03-attention-efficiency/) | `02-architecture-innovations/03-attention-efficiency/papers/dao2022-flashattention-fast-and-memory-efficient-exact-attention.pdf` |
| 2307.08691 | Dao 2023 — FlashAttention-2 | [2.4](../02-architecture-innovations/03-attention-efficiency/) | `02-architecture-innovations/03-attention-efficiency/papers/dao2023-flashattention-2-faster-attention-with-better-parallelism-and-work-partitioning.pdf` |
| 1911.02150 | Shazeer 2019 — MQA | [2.4](../02-architecture-innovations/03-attention-efficiency/) | `02-architecture-innovations/03-attention-efficiency/papers/shazeer2019-fast-transformer-decoding-with-one-write-head.pdf` |
| 2305.13245 | Ainslie 2023 — GQA | [2.4](../02-architecture-innovations/03-attention-efficiency/) | `02-architecture-innovations/03-attention-efficiency/papers/ainslie2023-gqa-training-generalized-multi-query-transformer-models-from-multi-head-checkpoints.pdf` |
| 1701.06538 | Shazeer 2017 — Sparse MoE | [2.5](../02-architecture-innovations/05-mixture-of-experts/) | `02-architecture-innovations/05-mixture-of-experts/papers/shazeer2017-outrageously-large-neural-networks-the-sparsely-gated-mixture-of-experts-layer.pdf` |
| 2006.16668 | Lepikhin 2020 — GShard | [2.5](../02-architecture-innovations/05-mixture-of-experts/) | `02-architecture-innovations/05-mixture-of-experts/papers/lepikhin2020-gshard-scaling-giant-models-with-conditional-computation.pdf` |
| 2101.03961 | Fedus 2021 — Switch Transformer | [2.5](../02-architecture-innovations/05-mixture-of-experts/) | `02-architecture-innovations/05-mixture-of-experts/papers/fedus2021-switch-transformers-scaling-to-trillion-parameter-models.pdf` |
| 2312.00752 | Gu 2023 — Mamba | [2.6](../02-architecture-innovations/06-alternative-architectures/) | `02-architecture-innovations/06-alternative-architectures/papers/gu2023-mamba-linear-time-sequence-modeling-with-selective-state-spaces.pdf` |

## Phase 3 — Lab Architectures

| ArXiv | Paper | Module | Local path |
|---|---|---|---|
| 2204.02311 | Chowdhery 2022 — PaLM | [3.2](../03-lab-architectures/01-google/) | `03-lab-architectures/01-google/papers/chowdhery2022-palm-scaling-language-modeling-with-pathways.pdf` |
| 2203.15556 | Hoffmann 2022 — Chinchilla | [3.2](../03-lab-architectures/01-google/), [4.1](../04-training-and-alignment/01-scaling-laws/) | `03-lab-architectures/01-google/papers/hoffmann2022-training-compute-optimal-large-language-models-chinchilla.pdf` |
| 2312.11805 | Gemini Team 2023 — Gemini | [3.2](../03-lab-architectures/01-google/) | `03-lab-architectures/01-google/papers/gemini-team2023-gemini-a-family-of-highly-capable-multimodal-models.pdf` |
| 2405.04434 | DeepSeek-AI 2024 — DeepSeek-V2 | [3.1](../03-lab-architectures/02-deepseek/) | `03-lab-architectures/02-deepseek/papers/deepseek-ai2024-deepseek-v2-a-strong-economical-and-efficient-mixture-of-experts-language-model.pdf` |
| 2412.19437 | DeepSeek-AI 2024 — DeepSeek-V3 | [3.1](../03-lab-architectures/02-deepseek/) | `03-lab-architectures/02-deepseek/papers/deepseek-ai2024-deepseek-v3-technical-report.pdf` |
| 2501.12948 | DeepSeek-AI 2025 — DeepSeek-R1 | [3.1](../03-lab-architectures/02-deepseek/), [4.4](../04-training-and-alignment/04-reasoning/) | `03-lab-architectures/02-deepseek/papers/deepseek-ai2025-deepseek-r1-incentivizing-reasoning-capability.pdf` |
| 2512.02556 | DeepSeek-AI 2025 — DeepSeek-V3.2 | [3.1](../03-lab-architectures/02-deepseek/) | `03-lab-architectures/02-deepseek/papers/deepseek-ai2025-deepseek-v3.2-pushing-the-frontier-of-open-llms.pdf` |
| 2606.19348 | DeepSeek-AI 2026 — DeepSeek-V4 | [3.1](../03-lab-architectures/02-deepseek/) | `03-lab-architectures/02-deepseek/papers/deepseek-ai2026-deepseek-v4-towards-highly-efficient-million-token-context-intelligence.pdf` |
| 2609.19969 | DeepSeek-AI 2026 — DeepSeek-V4.1-Flash | [3.1](../03-lab-architectures/02-deepseek/) | `03-lab-architectures/02-deepseek/papers/deepseek-ai2026-deepseek-v4.1-flash-pushing-the-limits-of-kv-cache-compression.pdf` |
| 2504.21801 | Ren et al. 2025 — DeepSeek-Prover-V2 | [3.1](../03-lab-architectures/02-deepseek/) | `03-lab-architectures/02-deepseek/papers/ren2025-deepseek-prover-v2-advancing-formal-mathematical-reasoning.pdf` |
| 2406.11704 | NVIDIA 2024 — Nemotron-4 340B | [3.4](../03-lab-architectures/03-nvidia/) | `03-lab-architectures/03-nvidia/papers/nvidia2024-nemotron-4-340b-technical-report.pdf` |
| 2504.03624 | NVIDIA 2025 — Nemotron-H (hybrid) | [3.4](../03-lab-architectures/03-nvidia/) | `03-lab-architectures/03-nvidia/papers/nvidia2025-nemotron-h-hybrid-mamba-transformer-models.pdf` |
| 2505.00949 | Bercovich 2025 — Llama-Nemotron | [3.4](../03-lab-architectures/03-nvidia/) | `03-lab-architectures/03-nvidia/papers/nvidia2025-llama-nemotron-efficient-reasoning-models.pdf` |
| 2405.17428 | Lee 2024 — NV-Embed | [3.4](../03-lab-architectures/03-nvidia/) | `03-lab-architectures/03-nvidia/papers/lee2024-nv-embed-improved-techniques-for-training-llms-as-generalist-embedding-models.pdf` |
| 2309.16609 | Bai 2023 — Qwen Technical Report | [3.3](../03-lab-architectures/04-qwen/) | `03-lab-architectures/04-qwen/papers/bai2023-qwen-technical-report.pdf` |
| 2407.10671 | Yang 2024 — Qwen2 Technical Report | [3.3](../03-lab-architectures/04-qwen/) | `03-lab-architectures/04-qwen/papers/yang2024-qwen2-technical-report.pdf` |
| 2505.09388 | Yang et al. 2025 — Qwen3 Technical Report | [3.3](../03-lab-architectures/04-qwen/) | `03-lab-architectures/04-qwen/papers/yang2025-qwen3-technical-report.pdf` |
| 2501.08313 | MiniMax 2025 — MiniMax-01 | [3.5](../03-lab-architectures/05-minimax/) | `03-lab-architectures/05-minimax/papers/minimax2025-minimax-01-scaling-foundation-models-with-lightning-attention.pdf` |
| 2606.13392 | MiniMax 2026 — MiniMax Sparse Attention (M3) | [3.5](../03-lab-architectures/05-minimax/) | `03-lab-architectures/05-minimax/papers/minimax2026-minimax-sparse-attention.pdf` |
| *(PDF-only)* | MiniMax 2026 — MiniMax-M4: Scaling Model Intelligence Under Compute Constraints | [3.5](../03-lab-architectures/05-minimax/) | `03-lab-architectures/05-minimax/papers/minimax2026-minimax-m4-scaling-intelligence-under-compute-constraints.pdf` |
| 2406.12793 | GLM Team 2024 — ChatGLM/GLM-4 | [3.6](../03-lab-architectures/06-glm/) | `03-lab-architectures/06-glm/papers/glm-team2024-glm-4-a-capable-multilingual-multimodal-model.pdf` |
| 2508.06471 | GLM-4.5 Team 2025 — GLM-4.5 (ARC) | [3.6](../03-lab-architectures/06-glm/) | `03-lab-architectures/06-glm/papers/glm-4.5-team2025-glm-4.5-agentic-reasoning-and-coding-foundation-models.pdf` |
| 2602.15763 | GLM-5 Team 2026 — GLM-5 | [3.6](../03-lab-architectures/06-glm/) | `03-lab-architectures/06-glm/papers/glm-5-team2026-glm-5-from-vibe-coding-to-agentic-engineering.pdf` |
| 2501.12599 | Kimi Team 2025 — Kimi K1.5 | [3.7](../03-lab-architectures/07-moonshot/) | `03-lab-architectures/07-moonshot/papers/kimi-team2025-kimi-k1.5-scaling-reinforcement-learning-with-llms.pdf` |
| 2507.20534 | Kimi Team 2025 — Kimi K2 | [3.7](../03-lab-architectures/07-moonshot/) | `03-lab-architectures/07-moonshot/papers/kimi-team2025-kimi-k2-open-agentic-intelligence.pdf` |
| 2510.26692 | Kimi Team 2025 — Kimi Linear | [3.7](../03-lab-architectures/07-moonshot/) | `03-lab-architectures/07-moonshot/papers/kimi-team2025-kimi-linear-an-expressive-efficient-attention-architecture.pdf` |
| 2602.02276 | Kimi Team 2026 — Kimi K2.5 | [3.7](../03-lab-architectures/07-moonshot/) | `03-lab-architectures/07-moonshot/papers/kimi-team2026-kimi-k2.5-visual-agentic-intelligence.pdf` |
| 2607.24653 | Kimi Team 2026 — Kimi K3: Open Frontier Intelligence | [3.7](../03-lab-architectures/07-moonshot/) | `03-lab-architectures/07-moonshot/papers/kimi-team2026-kimi-k3-open-frontier-intelligence.pdf` |

## Phase 4 — Training & Alignment

| ArXiv | Paper | Module | Local path |
|---|---|---|---|
| 2001.08361 | Kaplan 2020 — Scaling Laws | [4.1](../04-training-and-alignment/01-scaling-laws/) | `04-training-and-alignment/01-scaling-laws/papers/kaplan2020-scaling-laws-for-neural-language-models.pdf` |
| 2203.02155 | Ouyang 2022 — InstructGPT (RLHF) | [4.3](../04-training-and-alignment/03-alignment/) | `04-training-and-alignment/03-alignment/papers/ouyang2022-training-language-models-to-follow-instructions-with-human-feedback-instructgpt.pdf` |
| 2212.08073 | Bai 2022 — Constitutional AI | [4.3](../04-training-and-alignment/03-alignment/) | `04-training-and-alignment/03-alignment/papers/bai2022-constitutional-ai-harmlessness-from-ai-feedback.pdf` |
| 2305.18290 | Rafailov 2023 — DPO | [4.3](../04-training-and-alignment/03-alignment/) | `04-training-and-alignment/03-alignment/papers/rafailov2023-direct-preference-optimization-dpo.pdf` |
| 2201.11903 | Wei 2022 — Chain-of-Thought | [4.4](../04-training-and-alignment/04-reasoning/) | `04-training-and-alignment/04-reasoning/papers/wei2022-chain-of-thought-prompting-elicits-reasoning.pdf` |

## Phase 5 — Inference & Serving

| ArXiv | Paper | Module | Local path |
|---|---|---|---|
| 2309.06180 | Kwon 2023 — vLLM / PagedAttention | [5.1](../05-inference-and-serving/01-vllm-pagedattention/) | `05-inference-and-serving/01-vllm-pagedattention/papers/kwon2023-efficient-memory-management-for-llm-serving-with-pagedattention-vllm.pdf` |
| 2312.07104 | Zheng 2023 — SGLang / RadixAttention | [5.2](../05-inference-and-serving/02-sglang-radixattention/) | `05-inference-and-serving/02-sglang-radixattention/papers/zheng2023-sglang-efficient-execution-of-structured-language-model-programs.pdf` |
| 2308.16369 | Agrawal 2023 — SARATHI (chunked prefill) | [5.3](../05-inference-and-serving/03-scheduling-chunked-prefill/) | `05-inference-and-serving/03-scheduling-chunked-prefill/papers/agrawal2023-sarathi-efficient-llm-inference-by-piggybacking-decodes-with-chunked-prefills.pdf` |
| 2401.09670 | Zhong 2024 — DistServe (disaggregation) | [5.3](../05-inference-and-serving/03-scheduling-chunked-prefill/) | `05-inference-and-serving/03-scheduling-chunked-prefill/papers/zhong2024-distserve-disaggregating-prefill-and-decoding-for-goodput-optimized-llm-serving.pdf` |
| 2401.10774 | Cai 2024 — Medusa | [5.4](../05-inference-and-serving/04-speculative-decoding/) | `05-inference-and-serving/04-speculative-decoding/papers/cai2024-medusa-simple-llm-inference-acceleration-framework-with-multiple-decoding-heads.pdf` |
| 2401.15077 | Li 2024 — EAGLE | [5.4](../05-inference-and-serving/04-speculative-decoding/) | `05-inference-and-serving/04-speculative-decoding/papers/li2024-eagle-speculative-sampling-requires-rethinking-feature-uncertainty.pdf` |
| *(PDF-only)* | Cheng 2026 — DSpark (speculative decoding) | [5.4](../05-inference-and-serving/04-speculative-decoding/) | `05-inference-and-serving/04-speculative-decoding/papers/cheng2026-dspark-confidence-scheduled-speculative-decoding.pdf` |
| 2501.01005 | Ye 2025 — FlashInfer | [5.5](../05-inference-and-serving/05-attention-kernels/) | `05-inference-and-serving/05-attention-kernels/papers/ye2025-flashinfer-efficient-and-customizable-attention-engine-for-llm-inference-serving.pdf` |

## Cross-referenced (not a primary paper for any module, cited inline)

| ArXiv | Paper | Cited in |
|---|---|---|
| 2404.19737 | Gloeckle 2024 — Multi-Token Prediction (origin of MTP) | [3.1](../03-lab-architectures/02-deepseek/) |
| 1907.11692 | RoBERTa (on NSP) | [1.2](../01-foundations/03-bert/) |
| 2205.11916 | Kojima 2022 — Zero-shot CoT | [4.4](../04-training-and-alignment/04-reasoning/) |
| 2310.13523 | Schaeffer 2023 — Are Emergent Abilities a Mirage? | [4.1](../04-training-and-alignment/01-scaling-laws/), [1.3](../01-foundations/04-gpt-family/) |

---

## Notes on the corpus

- All **61 primary papers** are **downloaded locally** (verify with
  `find . -path "*/papers/*.pdf" | wc -l` — should be 122 in module folders + 61 in
  `assets/papers/` master mirror).
- **Kimi K3.1 Pro** has **no paper** in this index; it is documented from its HuggingFace model
  card and marked lab-reported in module 3.7. **Kimi K3** is arXiv `2607.24653`.
- **Qwen4-35B-A3B** has **no paper** in this index; it is documented from its HuggingFace model
  card and is marked lab-reported in module 3.3. **MiniMax-M4** has a technical-report PDF but no
  arXiv ID, so its index row is marked PDF-only; **DeepSeek-V4.1-Flash** is arXiv
  `2609.19969`.
- ArXiv IDs were verified against the arXiv API at build time. Two were corrected from
  commonly-mis-cited values: Nemotron-4 340B is `2406.11704` (not 2410.19012), MiniMax-01 is
  `2501.08313` (not 2501.08661).
- **GLM-4.5 has an arXiv technical report** ([2508.06471](https://arxiv.org/abs/2508.06471)) —
  an earlier version of this index incorrectly said it had no paper. Corrected. Module 3.6's
  GLM-4.5 section is now grounded in that abstract.
- **GLM-5** ([2602.15763](https://arxiv.org/abs/2602.15763)) is grounded in its abstract
  (adopts DSA, asynchronous RL). **No GLM-5.2 paper exists on arXiv** as of June 2026 — the
  latest GLM language-model paper is GLM-5. This is documented explicitly in module 3.6 rather
  than fabricated.
- **DeepSeek-V4** ([2606.19348](https://arxiv.org/abs/2606.19348)) and **MiniMax Sparse
  Attention / M3** ([2606.13392](https://arxiv.org/abs/2606.13392)) are grounded in their
  abstracts (read in full). For M3, the published paper describes MSA (the attention mechanism);
  the M3 model itself is released on HuggingFace but has no separate "M3 technical report" on
  arXiv — MSA is the architectural paper.
- The Moonshot/Kimi papers (module 3.7) were all verified via the arXiv API and their abstracts
  read in full before the module was written.
- The Phase 5 (inference & serving) papers (modules 5.1–5.5) are all grounded in their verbatim
  abstracts. **TensorRT-LLM has no single arXiv paper** — module 5.5 describes it from public
  documentation, clearly flagged as non-paper-sourced.
- **DSpark** (Cheng et al., 2026) is **not on arXiv** at time of writing (verified via the arXiv
  API — `ti:DSpark` returns no match). The full PDF is mirrored locally and is the primary source;
  module 5.4's DSpark section was written from the full PDF read in advance. It is a **serving-system
  drafter** co-deployed with the DeepSeek-V4 (preview) base models — *not* a new V4 base
  architecture — so it lives in module 5.4, cross-referenced from 3.1. Checkpoints are on HuggingFace
  and the training code is released as `DeepSpec`; benchmark/speedup numbers are self-reported.
