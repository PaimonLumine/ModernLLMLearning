# Scheduling — Chunked Prefill (SARATHI) & Prefill-Decode Disaggregation (DistServe)

> **Module 5.3** · Two scheduling innovations that fix the prefill/decode mismatch: prefill is
> **compute-bound** (processes the whole prompt at once, saturates the GPU), decode is
> **memory-bound** (one token per step, underutilizes compute). Naively batching them together
> wastes one or the other. SARATHI *interleaves* them (chunked prefill + decode piggybacking);
> DistServe *separates* them onto different GPUs.

**Papers (local in `./papers/`):**
- Agrawal, Panwar, Mohan, Kwatra, Gulavani, Ramjee — *SARATHI: Efficient LLM Inference by
  Piggybacking Decodes with Chunked Prefills*, 2023. ArXiv
  [2308.16369](https://arxiv.org/abs/2308.16369)
- Zhong, Liu, Chen, Hu, Zhu, Liu, Jin, Zhang — *DistServe: Disaggregating Prefill and Decoding
  for Goodput-optimized Large Language Model Serving*, 2024. ArXiv
  [2401.09670](https://arxiv.org/abs/2401.09670)

> **Source:** abstracts of [2308.16369](https://arxiv.org/abs/2308.16369) and
> [2401.09670](https://arxiv.org/abs/2401.09670), read in full.

---

## TL;DR (from the abstracts)

LLM inference has two phases with opposite compute profiles:
- **Prefill** (process the prompt): "effectively saturates GPU compute at small batch sizes."
- **Decode** (generate tokens): "results in low compute utilization as it generates one token at a
  time per request."

**SARATHI** (same-GPU interleaving): "employs chunked-prefills, which splits a prefill request
into equal sized chunks, and decode-maximal batching, which constructs a batch using a single
prefill chunk and populates the remaining slots with decodes." The prefill chunk saturates compute;
the decodes "piggyback" at near-zero marginal cost. Result: "up to **10× decode throughput**" and
"up to **1.33× end-to-end throughput**" (LLaMA-13B).

**DistServe** (cross-GPU disaggregation): "assigns prefill and decoding computation to different
GPUs, hence eliminating prefill-decoding interferences," and "co-optimizes the resource allocation
and parallelism strategy tailored for each phase." Result: "**7.4× more requests** or **12.6×
tighter SLO**" vs. SOTA, "while staying within latency constraints for >90% of requests."

## The problem before

The two phases have conflicting resource needs:

| Phase | Compute profile | Latency metric |
|---|---|---|
| Prefill | compute-bound (big matmul over the whole prompt) | TTFT (time to first token) |
| Decode | memory-bound (1 token, but reads all weights + KV) | TPOT (time per output token) |

Existing systems (Orca, vLLM's continuous batching) **colocate** them in one batch. This causes
"strong prefill-decoding interferences" (DistServe abstract): a big prefill in the batch stalls
the decodes (hurting TPOT), and many small decodes prevent a big prefill from saturating compute
(hurting TTFT). The system "has to prioritize one latency over the other, or over-provision
compute resources to meet both." Two papers, two solutions.

## How it works

### SARATHI — chunked prefill + decode piggybacking (same GPU)

Two ideas, per the abstract:

1. **Chunked prefills**: "splits a prefill request into equal sized chunks." Instead of processing
   a 4k-token prompt in one giant matmul, split it into, say, 512-token chunks. This makes prefill
   *chunkable* — you can interleave a chunk with other work rather than blocking on the whole prompt.
2. **Decode-maximal batching**: "constructs a batch using a single prefill chunk and populates the
   remaining slots with decodes." One prefill chunk (which saturates compute) + many decode
   requests (which are nearly free once compute is saturated) in the same batch. The decodes
   "**piggyback**" — "cost up to an order of magnitude less compared to a decode-only batch."

The key insight: decode is memory-bound, so once a prefill chunk has saturated the *compute*
units, the memory bandwidth still has headroom to do decode work for "free." Chunked prefill lets
you construct many such piggyback batches from one prefill request, "maximizing coverage of decodes
that can piggyback."

Bonus: "the uniform compute design of these batches ameliorates the imbalance between
micro-batches" in pipeline parallelism, "significantly reducing pipeline bubbles" — 6.29× bubble
reduction on GPT-3.

### DistServe — disaggregation (different GPUs)

SARATHI *interleaves* on one GPU; DistServe *separates* onto different GPUs:

- Prefill and decode run on **separate GPU pools**, so a big prefill can't stall decodes (no
  interference).
- Given the app's TTFT and TPOT requirements, DistServe "**co-optimizes the resource allocation
  and parallelism strategy tailored for each phase**" — e.g. prefill (compute-bound) gets more
  tensor-parallel GPUs; decode (memory-bound) gets a different config.
- "Places the two phases according to the serving cluster's bandwidth to minimize the
  communication caused by disaggregation" — the KV cache must transfer from the prefill GPU to
  the decode GPU, so placement respects network topology.

The result is "goodput" optimization: the max request rate servable *within both* TTFT and TPOT
constraints. By not coupling the two phases, each can be sized for its own latency target.

## SARATHI vs. DistServe — when to use which

| Aspect | SARATHI (interleave) | DistServe (disaggregate) |
|---|---|---|
| GPU usage | same GPU | different GPU pools |
| KV transfer | none (same GPU) | prefill→decode KV transfer over network |
| Best for | moderate scale, network-constrained | large scale, latency-critical, can afford extra GPUs |
| SLO flexibility | interleaved tradeoff | per-phase optimized |

In practice, modern frameworks (vLLM, SGLang, TensorRT-LLM) implement **chunked prefill**
(SARATHI's idea) as the default same-GPU scheduler; DistServe-style disaggregation is used at
large deployment scales where the extra GPU cost is justified by SLO requirements. The two are
complementary points on the same design axis.

## Where it sits in the curriculum

- This is the **scheduling layer** above PagedAttention (5.1, memory layout) and below the
  application. vLLM/SGLang compose all three: PagedAttention manages the cache, continuous
  batching + chunked prefill (SARATHI) schedules the requests, RadixAttention (5.2) shares
  prefixes.
- The prefill/decode distinction is intrinsic to autoregressive decoding (1.0); these techniques
  are the systems-level answer to the asymmetry the architecture creates.
- The "decode is memory-bound" fact is *why* the Phase-2 KV-cache compression (GQA, MLA, MSA)
  matters for serving: a smaller cache means decode reads less memory, closing the
  compute/bandwidth gap.

## Reproduction / verification notes

- SARATHI's throughput gains reproduce across models/hardware; chunked prefill is now a standard
  feature in vLLM/SGLang (verifiable by toggling it).
- DistServe's goodput gains are architecture-dependent (need a cluster with the prefill/decode
  split); the interference it eliminates is well-documented.
- The "decode is memory-bound" characterization is a robust empirical fact across GPU
  generations.

## Related in this repo

- The cache the scheduler manages: [vLLM/PagedAttention (5.1)](../01-vllm-pagedattention/).
- The memory-layout sharing layer: [SGLang/RadixAttention (5.2)](../02-sglang-radixattention/).
- Why decode is memory-bound (the KV cache): [Transformer anatomy (1.0)](../../01-foundations/02-transformer-anatomy/).
