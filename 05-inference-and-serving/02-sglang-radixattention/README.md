# SGLang — RadixAttention & Structured LM Programs

> **Module 5.2 ⭐** · SGLang attacks *redundant computation*: when many requests share a prefix
> (few-shot examples, system prompts, multi-turn chat history, RAG context), the KV cache for
> that prefix is recomputed for each. **RadixAttention** organizes the cache as a shared prefix
> tree (radix tree) so prefixes are computed once and reused. SGLang pairs this with a frontend
> DSL for structured multi-call LM programs.

**Paper:** Zheng, Yin, Xie, Sun, Huang, Yu, Cao, Kozyrakis, Stoica, Gonzalez, Barrett, Sheng —
*SGLang: Efficient Execution of Structured Language Model Programs*, 2023 (revised 2024).
**ArXiv:** [2312.07104](https://arxiv.org/abs/2312.07104)
**Local:** [`papers/zheng2023-sglang-efficient-execution-of-structured-language-model-programs.pdf`](./papers/zheng2023-sglang-efficient-execution-of-structured-language-model-programs.pdf)

> **Source:** abstract of [2312.07104](https://arxiv.org/abs/2312.07104), read in full.

---

## TL;DR (from the abstract)

LLMs are "increasingly used for complex tasks that require multiple generation calls, advanced
prompting techniques, control flow, and structured inputs/outputs," but "efficient systems are
lacking for programming and executing these applications." SGLang is "a system for efficient
execution of complex language model programs," with a frontend language (primitives for generation
and parallelism) and a runtime whose "novel optimizations" include **RadixAttention** "for KV
cache reuse and compressed finite state machines for faster structured output decoding." Result:
"up to **6.4× higher throughput** compared to state-of-the-art inference systems" on agent
control, reasoning, few-shot, JSON decoding, RAG, and multi-turn chat.

## The problem before

A modern LLM *application* (an agent, a RAG pipeline, a multi-turn chatbot) is not a single
`generate(prompt)` call — it's a *program* of many calls with shared context:

- A few-shot prompt with 5 examples shares the same example prefix across all queries.
- Multi-turn chat shares all prior turns' KV cache when the user sends a new message.
- RAG shares the retrieved-context prefix across multiple questions on the same documents.
- Agent workflows share the system prompt + tool descriptions across many tool calls.

Naively, each call recomputes the shared prefix's KV cache from scratch — pure waste. The prefix
is identical, but the system doesn't know that. SGLang's observation: the KV cache for shared
prefixes should be **reused, not recomputed**.

## How it works (per the abstract)

### RadixAttention — the KV cache as a radix tree

A **radix tree** (a.k.a. compressed trie) stores strings by their shared prefixes: the common
prefix is stored once, and branches diverge only where strings differ. SGLang applies this to KV
caches:

- Each request's KV cache is a path in a **radix tree of token sequences**.
- When a new request arrives, SGLang walks the tree to find the longest matching prefix already
  cached; that prefix's KV is **reused** (zero recomputation).
- Only the divergent suffix needs new prefill computation.
- The tree is managed with LRU eviction — old branches are freed when memory is needed.

So if 100 requests share a 4k-token system prompt, that prompt's KV cache is computed *once* and
reused 100 times — a 100× reduction in prefix-prefill FLOPs for that prompt. The abstract frames
this as "KV cache reuse," the core runtime optimization.

### The frontend DSL

SGLang also provides a **frontend language** with "primitives for generation and parallelism
control." This lets you write a multi-call LM program (e.g. "generate 5 reasoning branches in
parallel, pick the best") declaratively, and the runtime can optimize across calls — e.g.
scheduling the parallel branches to share prefix KV, or fusing their attention. This is the
"structured language model programs" part: the program structure is visible to the runtime, so it
can optimize globally rather than per-call.

### Compressed finite state machines for structured output

For **structured output** (JSON, regex-constrained generation), SGLang uses "compressed finite
state machines" — it compiles the output grammar into a FSM and compresses it so the per-token
masking (force valid tokens only) is cheaper. This accelerates constrained decoding, which is
otherwise slow because each step must intersect the model's logits with the grammar's allowed
tokens.

## Where it sits in the curriculum

- RadixAttention is **complementary to PagedAttention** (5.1): PagedAttention manages *memory
  layout* (no waste within a request's cache); RadixAttention manages *content sharing* (no
  recompute across requests with shared prefixes). A production system uses both — SGLang's
  runtime builds on paged-KV primitives and adds the radix-tree sharing layer.
- The **shared-prefix** scenario is exactly what long-context + few-shot + RAG workloads produce,
  so RadixAttention's gains compound with the long-context architectures of Phase 3.
- SGLang uses **FlashInfer** (5.5) as its attention kernel backend — the composable block-sparse
  format FlashInfer provides is what makes the radix-tree's non-contiguous KV layout efficient to
  attend over.

## Reproduction / verification notes

- The 6.4× throughput figure is task-dependent (largest gains on workloads with heavy prefix
  sharing, like few-shot and multi-turn); reproduce on your own workload.
- RadixAttention's reuse benefit is verifiable by construction (it's a cache-hit argument).
- SGLang is open-source and widely deployed; the radix-tree KV management is the core differentiator vs. vanilla vLLM.

## Related in this repo

- The memory-layout layer RadixAttention builds on: [vLLM/PagedAttention (5.1)](../01-vllm-pagedattention/).
- The kernel for non-contiguous KV: [FlashInfer (5.5)](../05-attention-kernels/).
- The workloads that produce shared prefixes: [RAG/in-context learning (1.3)](../../01-foundations/04-gpt-family/),
  long-context models (Phase 3).
