# vLLM — PagedAttention

> **Module 5.1 ⭐** · The foundational LLM-serving system. vLLM's PagedAttention applies the
> operating-system virtual-memory/paging idea to the KV cache, eliminating fragmentation and
> enabling zero-copy sharing. The 2–4× throughput gain made it the default serving backend.

**Paper:** Kwon, Li, Zhuang, Sheng, Zheng, Yu, Gonzalez, Zhang, Stoica — *Efficient Memory
Management for Large Language Model Serving with PagedAttention*, SOSP 2023.
**ArXiv:** [2309.06180](https://arxiv.org/abs/2309.06180)
**Local:** [`papers/kwon2023-efficient-memory-management-for-llm-serving-with-pagedattention-vllm.pdf`](./papers/kwon2023-efficient-memory-management-for-llm-serving-with-pagedattention-vllm.pdf)

> **Source:** abstract of [2309.06180](https://arxiv.org/abs/2309.06180), read in full before
> writing.

---

## TL;DR (from the abstract)

High-throughput LLM serving requires batching many requests, but the **KV cache** (1.0) per
request "is huge and grows and shrinks dynamically. When managed inefficiently, this memory can be
significantly wasted by fragmentation and redundant duplication, limiting the batch size."
PagedAttention is "an attention algorithm inspired by the classical virtual memory and paging
techniques in operating systems." Built on it, **vLLM** achieves "(1) near-zero waste in KV cache
memory and (2) flexible sharing of KV cache within and across requests." Result: "vLLM improves
the throughput of popular LLMs by **2–4×** with the same level of latency compared to the
state-of-the-art systems, such as FasterTransformer and Orca," with gains "more pronounced with
longer sequences, larger models, and more complex decoding algorithms."

## The problem before

Naive KV-cache management allocates a **contiguous block** of memory per request, sized for the
*maximum* possible output length. This wastes memory in two ways:

1. **Fragmentation** — requests have variable actual lengths; the reserved-but-unused space
   between allocations is wasted, and external fragmentation accumulates as requests come and go.
2. **Redundant duplication** — when multiple sequences share a prefix (parallel sampling, beam
   search, few-shot prompts with a common prefix), the KV cache for that prefix is recomputed and
   stored *separately* for each sequence.

The consequence: the GPU's HBM fills with waste, so the batch size (and thus throughput) is
capped far below what the hardware could support. The abstract identifies this as the core
limitation: waste "limits the batch size."

## How it works (per the abstract)

### The OS paging analogy

An operating system doesn't allocate physical memory contiguously for a process — it uses
**pages** (fixed-size blocks) mapped to the process's *virtual* address space via a **page
table**. This lets non-contiguous physical memory appear contiguous to the process, and lets
multiple processes share physical pages (copy-on-write, shared libraries).

PagedAttention applies this to the KV cache:

- The KV cache is stored in **fixed-size blocks** (pages) in physical HBM, *not* contiguously per
  request.
- Each request has a **block table** mapping its *logical* KV positions to *physical* block IDs —
  the page-table equivalent.
- The attention kernel (modified) follows the block table to gather the right blocks per request.

**Result:** near-zero fragmentation (a request only occupies the blocks it actually uses, freed
immediately when done) and **zero-copy sharing** — sequences with a shared prefix point to the
same physical blocks for that prefix (copy-on-write when they diverge).

### What this unlocks

- **Larger batch sizes** — the memory formerly wasted on fragmentation now holds more requests →
  higher throughput.
- **Cheap parallel sampling / beam search** — `k` sampled sequences from one prompt share the
  prompt's entire KV cache; only the divergent suffixes get new blocks. This is the "flexible
  sharing of KV cache within and across requests" the abstract highlights.
- **Better at long context** — the gains are "more pronounced with longer sequences" because
  fragmentation waste scales with cache size.

### Continuous batching (the scheduling piece vLLM also pioneered)

vLLM combines PagedAttention with **continuous (iteration-level) batching**: rather than waiting
for a batch of requests to all finish before starting a new batch (static batching), vLLM admits
new requests and evicts finished ones *every decode step*. This keeps the GPU saturated — there's
always a full batch. (The formal scheduling techniques are covered in 5.3.)

## Where it sits in the curriculum

- **The KV cache** that PagedAttention manages is the same one Phase 2 compresses (GQA 2.4, MLA
  3.1, MSA 3.5). PagedAttention doesn't change the cache's *size* — it changes how the
  *existing* cache is laid out in memory. The two compose: a smaller cache (MLA) + efficient
  layout (PagedAttention) = maximal throughput.
- **The attention kernel** had to be modified to follow the block table — this is the kind of
  paged-KV-aware kernel that FlashInfer (5.5) generalizes.
- vLLM is the **base layer** that SGLang (5.2) and most open serving stacks build on or borrow
  from.

## Reproduction / verification notes

- The 2–4× throughput gain reproduces across many open benchmarks; vLLM is the de-facto open
  serving baseline.
- PagedAttention's memory-efficiency is verifiable by construction (it's a layout argument).
- The original paper compares against FasterTransformer and Orca (2022-era SOTA); modern
  comparisons are against newer systems, but PagedAttention's core idea is unchanged and universal.

## Related in this repo

- The cache being managed: [Transformer anatomy / KV cache (1.0)](../../01-foundations/02-transformer-anatomy/),
  [GQA/FlashAttention (2.4)](../../02-architecture-innovations/03-attention-efficiency/).
- The kernel that handles paged KV: [FlashInfer (5.5)](../05-attention-kernels/).
- The scheduling layer vLLM also uses: [chunked prefill (5.3)](../03-scheduling-chunked-prefill/).
