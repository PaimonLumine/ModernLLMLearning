# 第五阶段 — 推理与服务框架

> 前四个阶段构建的模型如何真正*部署*为高吞吐、低延迟的服务。本阶段与架构故事互补：第二阶段减小
> KV cache 的*规模*（GQA、MLA、MSA）；第五阶段降低其*使用成本*（PagedAttention、分块预填充、
> RadixAttention、推测解码）。各框架（vLLM、SGLang、TensorRT-LLM）组合了这些技术。

![serving stack](../assets/svg/llm-serving-stack.svg)

---

## 本阶段为何存在

一个训练好的 LLM 只是权重。要将其服务给用户，你必须：把权重加载到 GPU 上，处理
输入的提示（prompt，**预填充，prefill**），逐个生成 token（**解码，decode**），并管理
随上下文增长的每请求 **KV cache**（1.0）。其中每一项都有瓶颈：

| 瓶颈 | 症状 | 修复（本阶段） | 模块 |
|---|---|---|---|
| **内存浪费** | KV cache 碎片化/重复 → 批次规模小 | PagedAttention（操作系统分页类比） | [5.1](./01-vllm-pagedattention/) |
| **算力利用不足** | 解码受内存带宽限制（每步 1 个 token，GPU 利用率低） | 分块预填充（chunked prefill）+ 连续批处理（continuous batching）；预填充/解码分离（disaggregation） | [5.3](./03-scheduling-chunked-prefill/) |
| **冗余计算** | 相同的共享前缀每请求重算 | RadixAttention（KV cache 作为共享前缀树） | [5.2](./02-sglang-radixattention/) |
| **顺序延迟** | 每次前向传播一个 token — 无法并行 | 推测解码（speculative decoding，预测 k 个 token，一次验证） | [5.4](./04-speculative-decoding/) |
| **内核低效** | attention 内核不处理分页/稀疏 KV | FlashInfer（可组合的块稀疏 attention 内核） | [5.5](./05-attention-kernels/) |

## 各框架（各自组合了哪些技术）

| 框架 | 来源 | 关键技术 | 开源？ |
|---|---|---|---|
| **vLLM** | UC Berkeley（2023） | PagedAttention + 连续批处理 + FlashAttention | 是 |
| **SGLang** | UC Berkeley（2023） | RadixAttention + 前端 DSL + FlashInfer | 是 |
| **TensorRT-LLM** | NVIDIA | 融合内核 + 在途批处理（in-flight batching）+ FP8 量化 | 是 |
| **TGI** | HuggingFace | 连续批处理 + FlashAttention | 是 |
| **FlashInfer** | U Washington/OSDI（2025） | 可组合的 attention 内核引擎（集成进 vLLM/SGLang） | 是 |

这些*并非*互斥 — FlashInfer 是被 vLLM 和 SGLang *使用*的内核引擎；
TensorRT-LLM 实现了它自己的 PagedAttention 和分块预填充的对应物。技术才是
实质；框架只是封装 + 工程。

## 与课程其余部分的联系

- 第二阶段缩小其*规模*的 **KV cache**（1.0），正是本阶段优化其*管理*的同一个 cache。
  PagedAttention 是对 GQA/MLA 已压缩的 cache 的操作系统内存管理式解答。
- **推测解码**（5.4）是 **MTP** 头（3.1，DeepSeek-V3）在推理时的使用 — 这些头在
  预训练期间训练 — 这是直接的架构→服务联系。
- **FlashInfer**（5.5）将 **FlashAttention**（2.4）扩展到服务所需的
  分页/块稀疏 KV 布局。
- 第三阶段的长上下文模型（MiniMax-M3 的 MSA，DeepSeek-V4 的 CSA+HCA）*被设计*为
  由本栈高效服务 — 架构与服务层协同演化。

## 模块

| # | 模块 | 论文 | ArXiv |
|---|---|---|---|
| 5.1 ⭐ | [vLLM / PagedAttention](./01-vllm-pagedattention/) | Kwon et al. 2023 | [2309.06180](https://arxiv.org/abs/2309.06180) |
| 5.2 ⭐ | [SGLang / RadixAttention](./02-sglang-radixattention/) | Zheng et al. 2023 | [2312.07104](https://arxiv.org/abs/2312.07104) |
| 5.3 | [调度：分块预填充与分离](./03-scheduling-chunked-prefill/) | SARATHI (Agrawal 2023), DistServe (Zhong 2024) | [2308.16369](https://arxiv.org/abs/2308.16369), [2401.09670](https://arxiv.org/abs/2401.09670) |
| 5.4 | [推测解码](./04-speculative-decoding/) | Medusa (Cai 2024), EAGLE (Li 2024) | [2401.10774](https://arxiv.org/abs/2401.10774), [2401.15077](https://arxiv.org/abs/2401.15077) |
| 5.5 | [服务用 attention 内核](./05-attention-kernels/) | FlashInfer (Ye 2025) | [2501.01005](https://arxiv.org/abs/2501.01005) |

> **来源。** 本阶段的每个模块都基于其论文的逐字摘要（写作前已完整阅读）。TensorRT-LLM 没有单一的 arXiv 论文；它是从公开文档描述的，并与论文形式化的技术交叉引用。
