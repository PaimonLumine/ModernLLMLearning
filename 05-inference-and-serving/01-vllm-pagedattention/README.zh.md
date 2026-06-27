# vLLM — PagedAttention

> **模块 5.1 ⭐** · 基础性的 LLM 服务系统。vLLM 的 PagedAttention 将
> 操作系统虚拟内存/分页思想应用于 KV cache，消除碎片化并
> 实现零拷贝共享。2–4× 的吞吐增益使其成为默认的服务后端。

**论文：** Kwon, Li, Zhuang, Sheng, Zheng, Yu, Gonzalez, Zhang, Stoica — *Efficient Memory
Management for Large Language Model Serving with PagedAttention*, SOSP 2023.
**ArXiv:** [2309.06180](https://arxiv.org/abs/2309.06180)
**本地：** [`papers/kwon2023-efficient-memory-management-for-llm-serving-with-pagedattention-vllm.pdf`](./papers/kwon2023-efficient-memory-management-for-llm-serving-with-pagedattention-vllm.pdf)

> **来源：** [2309.06180](https://arxiv.org/abs/2309.06180) 的摘要，写作前已完整阅读。

---

## TL;DR（据摘要）

高吞吐 LLM 服务需要批处理大量请求，但每请求的 **KV cache**（1.0）“体积巨大且动态增减。当管理低效时，这块内存会因碎片化和冗余复制而被显著浪费，从而限制批次规模。”PagedAttention 是“一种受操作系统中经典虚拟内存与分页技术启发的注意力算法。”在此之上构建的 **vLLM** 实现了“（1）KV cache 内存近乎零浪费，以及（2）在请求内和跨请求之间灵活共享 KV cache。”结果：“与 FasterTransformer 和 Orca 等最先进系统相比，vLLM 在相同延迟水平下将主流 LLM 的吞吐提升 **2–4×**”，且增益“在更长的序列、更大的模型和更复杂的解码算法下更为显著。”

## 此前的问题

朴素的 KV cache 管理为每个请求分配一块**连续内存（contiguous block）**，按*最大*可能输出长度预留。这以两种方式浪费内存：

1. **碎片化（fragmentation）** — 请求的实际长度可变；各分配之间预留但未使用的空间被浪费，且随着请求来去，外部碎片化不断累积。
2. **冗余复制（redundant duplication）** — 当多个序列共享一个前缀（并行采样、束搜索、带有公共前缀的少样本提示）时，该前缀的 KV cache 会被重算并*分别*存储于每个序列。

后果：GPU 的 HBM 被浪费填满，于是批次规模（进而吞吐）被限制在远低于硬件所能支持的水平。摘要将此识别为核心局限：浪费“限制了批次规模。”

## 工作原理（据摘要）

### 操作系统分页类比

操作系统不会为一个进程连续分配物理内存 — 它使用**页（pages，固定大小的块）**，通过**页表（page table）**映射到进程的*虚拟*地址空间。这使得非连续的物理内存对进程显得连续，并允许多个进程共享物理页（写时复制、共享库）。

PagedAttention 将此应用于 KV cache：

- KV cache 以**固定大小的块**（页）存储于物理 HBM 中，*并非*按请求连续存储。
- 每个请求有一个**块表（block table）**，将其*逻辑* KV 位置映射到*物理*块 ID — 即页表的对应物。
- （修改后的）attention 内核沿块表为每个请求收集正确的块。

**结果：** 近乎零碎片化（一个请求只占用它实际使用的块，完成时立即释放）以及**零拷贝共享（zero-copy sharing）** — 共享前缀的序列指向该前缀相同的物理块（当它们分叉时写时复制）。

### 这解锁了什么

- **更大的批次规模** — 原本浪费于碎片化的内存现在容纳更多请求 → 更高吞吐。
- **低成本的并行采样/束搜索** — 从一个 prompt 采样的 `k` 个序列共享该 prompt 的整个 KV cache；只有分叉的后缀获得新块。这就是摘要所强调的“在请求内和跨请求之间灵活共享 KV cache”。
- **长上下文表现更佳** — 增益“在更长的序列下更为显著”，因为碎片化浪费随 cache 规模而增长。

### 连续批处理（vLLM 同样开创的调度部分）

vLLM 将 PagedAttention 与**连续（迭代级）批处理**结合：不是等待一批请求全部完成再开始新批次（静态批处理），vLLM 在*每个解码步*接纳新请求并驱逐已完成的请求。这使 GPU 保持饱和 — 始终有一个满批次。（正式的调度技术在 5.3 中讲述。）

## 在课程中的位置

- PagedAttention 管理的 **KV cache** 与第二阶段压缩的是同一个（GQA 2.4、MLA 3.1、MSA 3.5）。PagedAttention 不改变 cache 的*规模* — 它改变*现有* cache 在内存中的布局方式。二者组合：更小的 cache（MLA）+ 高效布局（PagedAttention）= 最大吞吐。
- **attention 内核**必须被修改以沿块表工作 — 这正是 FlashInfer（5.5）所泛化的那种感知分页 KV 的内核。
- vLLM 是 **base layer**（基础层），SGLang（5.2）和大多数开源服务栈在其上构建或从中借鉴。

## 复现/验证说明

- 2–4× 的吞吐增益在许多开源基准上可复现；vLLM 是事实上的开源服务基线。
- PagedAttention 的内存效率可由构造验证（它是一个布局论证）。
- 原论文与 FasterTransformer 和 Orca（2022 年代的 SOTA）对比；现代对比针对更新系统，但 PagedAttention 的核心思想不变且通用。

## 本仓库中的相关内容

- 被管理的 cache：[Transformer 结构 / KV cache (1.0)](../../01-foundations/02-transformer-anatomy/)、
  [GQA/FlashAttention (2.4)](../../02-architecture-innovations/03-attention-efficiency/)。
- 处理分页 KV 的内核：[FlashInfer (5.5)](../05-attention-kernels/)。
- vLLM 也使用的调度层：[分块预填充 (5.3)](../03-scheduling-chunked-prefill/)。
