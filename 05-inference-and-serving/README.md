# Phase 5 — Inference & Serving Frameworks

> How the models built in Phases 1–4 are actually *deployed* as high-throughput, low-latency
> services. This phase is the complement to the architecture story: Phase 2 reduces the KV-cache
> *size* (GQA, MLA, MSA); Phase 5 reduces the *cost of using it* (PagedAttention, chunked
> prefill, RadixAttention, speculative decoding). The frameworks (vLLM, SGLang, TensorRT-LLM)
> compose these techniques.

![serving stack](../assets/svg/llm-serving-stack.svg)

---

## Why this phase exists

A trained LLM is just weights. To serve it to users you must: load the weights onto GPUs, process
incoming prompts (**prefill**), generate tokens one-at-a-time (**decode**), and manage the
per-request **KV cache** (1.0) that grows with context. Each of these has a bottleneck:

| Bottleneck | Symptom | Fix (this phase) | Module |
|---|---|---|---|
| **Memory waste** | KV cache fragmented/duplicated → small batch size | PagedAttention (OS paging analogy) | [5.1](./01-vllm-pagedattention/) |
| **Compute underutilization** | decode is memory-bound (1 token/step, low GPU util) | chunked prefill + continuous batching; prefill/decode disaggregation | [5.3](./03-scheduling-chunked-prefill/) |
| **Redundant computation** | same shared prefix recomputed per request | RadixAttention (KV cache as a shared prefix tree) | [5.2](./02-sglang-radixattention/) |
| **Sequential latency** | one token per forward pass — can't parallelize | speculative decoding (predict k tokens, verify in one pass) | [5.4](./04-speculative-decoding/) |
| **Kernel inefficiency** | attention kernel doesn't handle paged/sparse KV | FlashInfer (composable block-sparse attention kernels) | [5.5](./05-attention-kernels/) |

## The frameworks (which techniques each composes)

| Framework | Origin | Key techniques | Open-source? |
|---|---|---|---|
| **vLLM** | UC Berkeley (2023) | PagedAttention + continuous batching + FlashAttention | yes |
| **SGLang** | UC Berkeley (2023) | RadixAttention + frontend DSL + FlashInfer | yes |
| **TensorRT-LLM** | NVIDIA | fused kernels + in-flight batching + FP8 quantization | yes |
| **TGI** | HuggingFace | continuous batching + FlashAttention | yes |
| **FlashInfer** | U Washington/OSDI (2025) | composable attention kernel engine (integrated into vLLM/SGLang) | yes |

These are *not* mutually exclusive — FlashInfer is a kernel engine *used by* vLLM and SGLang;
TensorRT-LLM implements its own analog of PagedAttention and chunked prefill. The techniques are
the substance; the frameworks are packaging + engineering.

## How this connects to the rest of the curriculum

- The **KV cache** (1.0) whose *size* Phase 2 shrinks is the same cache whose *management* this
  phase optimizes. PagedAttention is the OS-memory-management answer to the cache that GQA/MLA
  already compressed.
- **Speculative decoding** (5.4) is the inference-time use of the **MTP** heads (3.1, DeepSeek-V3)
  that were trained during pretraining — a direct architecture→serving link.
- **FlashInfer** (5.5) extends **FlashAttention** (2.4) to the paged/block-sparse KV layouts that
  serving requires.
- The long-context models of Phase 3 (MiniMax-M3's MSA, DeepSeek-V4's CSA+HCA) are *designed* to
  be served efficiently by this stack — the architecture and serving layers co-evolved.

## Modules

| # | Module | Paper(s) | ArXiv |
|---|---|---|---|
| 5.1 ⭐ | [vLLM / PagedAttention](./01-vllm-pagedattention/) | Kwon et al. 2023 | [2309.06180](https://arxiv.org/abs/2309.06180) |
| 5.2 ⭐ | [SGLang / RadixAttention](./02-sglang-radixattention/) | Zheng et al. 2023 | [2312.07104](https://arxiv.org/abs/2312.07104) |
| 5.3 | [Scheduling: chunked prefill & disaggregation](./03-scheduling-chunked-prefill/) | SARATHI (Agrawal 2023), DistServe (Zhong 2024) | [2308.16369](https://arxiv.org/abs/2308.16369), [2401.09670](https://arxiv.org/abs/2401.09670) |
| 5.4 | [Speculative decoding](./04-speculative-decoding/) | Medusa (Cai 2024), EAGLE (Li 2024) | [2401.10774](https://arxiv.org/abs/2401.10774), [2401.15077](https://arxiv.org/abs/2401.15077) |
| 5.5 | [Attention kernels for serving](./05-attention-kernels/) | FlashInfer (Ye 2025) | [2501.01005](https://arxiv.org/abs/2501.01005) |

> **Sourcing.** Every module in this phase is grounded in the verbatim abstracts of its papers
> (read in full before writing). TensorRT-LLM has no single arXiv paper; it is described from its
> public documentation and cross-referenced against the techniques the papers formalize.
