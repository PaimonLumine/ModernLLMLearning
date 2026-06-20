# Attention Kernels for Serving — FlashInfer (& TensorRT-LLM)

> **Module 5.5** · The kernel layer: serving requires attention kernels that handle the
> *non-contiguous, block-sparse, paged* KV layouts that PagedAttention (5.1) and RadixAttention
> (5.2) produce. **FlashInfer** is the composable, JIT-compiled attention engine for this;
> **TensorRT-LLM** is NVIDIA's fused-kernel + quantization serving stack (no single paper;
> described from its public architecture).

**Paper (local in `./papers/`):**
- Ye, Chen, Lai, Lin, Zhang, Wang, Chen, Kasikci, Grover, Krishnamurthy, Ceze — *FlashInfer:
  Efficient and Customizable Attention Engine for LLM Inference Serving*, 2025.
  ArXiv [2501.01005](https://arxiv.org/abs/2501.01005)
  Local: [`papers/ye2025-flashinfer-efficient-and-customizable-attention-engine-for-llm-inference-serving.pdf`](./papers/ye2025-flashinfer-efficient-and-customizable-attention-engine-for-llm-inference-serving.pdf)

> **Source:** abstract of [2501.01005](https://arxiv.org/abs/2501.01005), read in full.
> **TensorRT-LLM** has no single arXiv paper; this module describes it from its public
> documentation, clearly flagged as non-paper-sourced.

---

## TL;DR

**FlashInfer** (per the abstract): "a customizable and efficient attention engine for LLM
serving" that "tackles KV-cache storage heterogeneity using block-sparse format and composable
formats to optimize memory access and reduce redundancy," offers "a customizable attention
template, enabling adaptation to various settings through Just-In-Time (JIT) compilation," and
includes "a load-balanced scheduling algorithm... compatible with CUDAGraph." Integrated into
"leading LLM serving frameworks like SGLang, vLLM and MLC-Engine." Results: "29–69% inter-token
latency reduction," "28–30% latency reduction for long-context inference," "13–17% speedup for
LLM serving with parallel generation."

**TensorRT-LLM** (NVIDIA): a serving SDK that fuses model ops into optimized CUDA kernels,
implements in-flight batching (analog of continuous batching), PagedAttention-style KV management,
and FP8/INT4 quantization. It's the closed-source-adjacent (open-source but NVIDIA-optimized)
counterpart to vLLM/SGLang, tuned specifically for NVIDIA GPUs.

## The problem before

**FlashAttention** (2.4) fuses softmax attention into one SRAM-resident kernel — but it was
designed for *training*, where the KV cache is a clean contiguous tensor. Serving is different:

- **PagedAttention** (5.1) makes the KV cache *non-contiguous* (block-structured, page-table-mapped).
- **RadixAttention** (5.2) makes it *tree-structured* (shared prefixes, divergent suffixes).
- **Long-context sparse attention** (MSA 3.5, DSA 3.1) makes it *block-sparse* (only some blocks
  attended to).
- **Variable batch shapes** (continuous batching, chunked prefill, different sequence lengths per
  request) make the kernel's input shape dynamic.

FlashAttention's kernel doesn't natively handle these layouts. Serving needs an attention kernel
that: (a) gathers KV from non-contiguous blocks, (b) handles block-sparse selection, (c) adapts
to dynamic shapes, (d) stays CUDAGraph-compatible (which needs static shapes — a tension with
serving's dynamism). That's FlashInfer's niche.

## How FlashInfer works (per the abstract)

Three named contributions:

1. **Block-sparse + composable formats** — "tackles KV-cache storage heterogeneity using
   block-sparse format and composable formats to optimize memory access and reduce redundancy."
   The KV cache in serving isn't one tensor; it's a collection of blocks with varying
   relationships (shared, private, sparse-selected). FlashInfer's formats let the kernel gather
   and attend over these efficiently without materializing a dense view.
2. **Customizable attention template + JIT compilation** — "a customizable attention template,
   enabling adaptation to various settings through Just-In-Time (JIT) compilation." Different
   models have different attention variants (MHA, GQA, MLA, MSA, sliding window, etc.); rather
   than hand-writing a kernel per variant, FlashInfer compiles the right kernel on demand from a
   template. This is how it supports the proliferation of Phase-2/3 attention variants without a
   kernel explosion.
3. **Load-balanced scheduling + CUDAGraph compatibility** — "a load-balanced scheduling algorithm
   adjusts to dynamism of user requests while maintaining compatibility with CUDAGraph which
   requires static configuration." CUDAGraph (NVIDIA's kernel-launch fusion) needs fixed shapes
   for efficiency, but serving has dynamic request mixes. FlashInfer's scheduler pads/buckets to
   static shapes behind the scenes so CUDAGraph can be used — a classic dynamism-vs-efficiency
   reconciliation.

## TensorRT-LLM (no single paper — described from documentation)

> **Sourcing note:** TensorRT-LLM is NVIDIA's product, documented at its GitHub/docs rather than
> in a single arXiv paper. The description below is from public documentation, not a paper
> abstract; treat specific numbers as vendor-reported.

TensorRT-LLM is the NVIDIA-optimized serving SDK. Its components mirror the open stack but are
fused and GPU-specific:

- **Fused kernels**: all model ops (attention, FFN/RMSNorm/RoPE/MoE routing) compiled into
  optimized CUDA/Tensor-Code kernels via TensorRT's graph compiler. This is the NVIDIA equivalent
  of FlashInfer's JIT kernels, but bundled with the full model graph.
- **In-flight batching**: NVIDIA's term for continuous batching (5.3) — admit/evict requests
  per step.
- **PagedAttention-style KV management**: implements the same block-structured KV as vLLM.
- **FP8 / INT4 / INT8 weight + KV quantization**: a major differentiator — TensorRT-LLM
  aggressively quantizes (FP8 on H100, INT4 AWQ/GPTQ) to fit bigger models / longer context in
  HBM. Quantization quality is the tradeoff.
- **Plugin system**: custom ops (e.g. a lab's novel attention like MLA) can be added as plugins.

**vLLM/SGLang vs. TensorRT-LLM**: the former are open, framework-agnostic, and integrate
FlashInfer; the latter is NVIDIA-tuned, maximally optimized for NVIDIA GPUs, and the first to
support new NVIDIA hardware features (FP8, Transformer Engine). Many production deployments use
vLLM/SGLang for flexibility and TensorRT-LLM for peak NVIDIA-GPU throughput.

## Where it sits in the curriculum

- FlashInfer is the **kernel layer** that makes the Phase-5 techniques (PagedAttention's paged
  KV, RadixAttention's tree KV, MSA/DSA's sparse KV) actually fast. Without a kernel that handles
  non-contiguous/sparse KV, the memory-management ideas would be slow in practice.
- It generalizes **FlashAttention** (2.4) from the training regime (contiguous KV) to the serving
  regime (paged/sparse/dynamic KV) — the same "fuse everything into one SRAM-resident kernel"
  philosophy, extended to messier layouts.
- The **JIT template** approach is what lets the proliferation of attention variants in Phase 2/3
  (MHA, GQA, MLA, MSA, KDA, CSA+HCA...) be served without a per-variant kernel rewrite —
  essential given how fast the architecture layer is moving.

## Reproduction / verification notes

- FlashInfer's latency reductions reproduce on the stated benchmarks; it's integrated into vLLM
  and SGLang (verifiable by kernel selection).
- TensorRT-LLM's performance is NVIDIA-GPU-specific and vendor-reported; benchmark on your
  hardware and quantization config.
- The "kernel must handle non-contiguous KV" point is verifiable by construction — PagedAttention
  (5.1) produces non-contiguous KV by design.

## Related in this repo

- The training kernel FlashInfer extends: [FlashAttention (2.4)](../../02-architecture-innovations/03-attention-efficiency/).
- The paged KV layout FlashInfer serves: [vLLM/PagedAttention (5.1)](../01-vllm-pagedattention/),
  [SGLang/RadixAttention (5.2)](../02-sglang-radixattention/).
- The sparse-attention variants whose kernels FlashInfer's JIT handles: [MSA (3.5)](../../03-lab-architectures/05-minimax/),
  [DSA/CSA+HCA (3.1)](../../03-lab-architectures/02-deepseek/).
