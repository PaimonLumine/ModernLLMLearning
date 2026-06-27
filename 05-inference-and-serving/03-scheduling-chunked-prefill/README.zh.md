# 调度 — 分块预填充（SARATHI）与预填充-解码分离（DistServe）

> **模块 5.3** · 两项修复预填充/解码失配的调度创新：预填充是**计算受限（compute-bound）**的（一次性处理整个 prompt，饱和 GPU），解码是**内存带宽受限（memory-bound）**的（每步一个 token，未充分利用算力）。朴素地将二者一起批处理会浪费其中之一。SARATHI 将二者*交织*（分块预填充 + 解码搭便车）；DistServe 将二者*分离*到不同 GPU 上。

**论文（本地位于 `./papers/`）：**
- Agrawal, Panwar, Mohan, Kwatra, Gulavani, Ramjee — *SARATHI: Efficient LLM Inference by
  Piggybacking Decodes with Chunked Prefills*, 2023. ArXiv
  [2308.16369](https://arxiv.org/abs/2308.16369)
- Zhong, Liu, Chen, Hu, Zhu, Liu, Jin, Zhang — *DistServe: Disaggregating Prefill and Decoding
  for Goodput-optimized Large Language Model Serving*, 2024. ArXiv
  [2401.09670](https://arxiv.org/abs/2401.09670)

> **来源：** [2308.16369](https://arxiv.org/abs/2308.16369) 与
> [2401.09670](https://arxiv.org/abs/2401.09670) 的摘要，已完整阅读。

---

## TL;DR（据摘要）

LLM 推理有两个计算特征相反的阶段：
- **预填充**（处理 prompt）：“在小批次下即可有效饱和 GPU 算力。”
- **解码**（生成 token）：“由于每个请求一次只生成一个 token，导致算力利用率低。”

**SARATHI**（同 GPU 交织）：“采用分块预填充（chunked-prefills），将一个预填充请求切分为等大小的块；以及解码最大化批处理（decode-maximal batching），用一个预填充块构造批次并用解码填充其余槽位。”预填充块饱和算力；解码以近乎零的边际成本“搭便车（piggyback）”。结果：“解码吞吐提升达 **10×**”且“端到端吞吐提升达 **1.33×**”（LLaMA-13B）。

**DistServe**（跨 GPU 分离）：“将预填充与解码计算分配到不同 GPU，从而消除预填充-解码干扰”，并“为每个阶段量身定制地协同优化资源分配与并行策略”。结果：相对 SOTA“**多承载 7.4× 的请求**或 **SLO 收紧 12.6×**”，“同时为 >90% 的请求保持在延迟约束内。”

## 此前的问题

两个阶段有冲突的资源需求：

| 阶段 | 计算特征 | 延迟指标 |
|---|---|---|
| 预填充 | 计算受限（对整个 prompt 的大矩阵乘） | TTFT（首 token 延迟，time to first token） |
| 解码 | 内存带宽受限（1 个 token，但读取所有权重 + KV） | TPOT（每输出 token 延迟，time per output token） |

现有系统（Orca、vLLM 的连续批处理）将二者**共置（colocate）**于一个批次中。这导致“强烈的预填充-解码干扰”（DistServe 摘要）：批次中的一个大预填充会拖延解码（损害 TPOT），而许多小解码会阻止大预填充饱和算力（损害 TTFT）。系统“不得不在两种延迟之间优先其一，或过度配置算力资源以满足两者。”两篇论文，两种方案。

## 工作原理

### SARATHI — 分块预填充 + 解码搭便车（同 GPU）

据摘要，两个想法：

1. **分块预填充**：“将一个预填充请求切分为等大小的块。”不是在一个巨型矩阵乘中处理 4k-token 的 prompt，而是将其切分为例如 512-token 的块。这使预填充变得*可分块* — 你可以将一个块与其他工作交织，而非阻塞在整段 prompt 上。
2. **解码最大化批处理**：“用一个预填充块构造批次并用解码填充其余槽位。”一个预填充块（饱和算力）+ 同一批次中许多解码请求（一旦算力饱和便近乎免费）。解码“**搭便车**” — “成本相比纯解码批次低达一个数量级。”

关键洞察：解码是内存带宽受限的，因此一旦预填充块饱和了*算力*单元，内存带宽仍有余量“免费”做解码工作。分块预填充让你能从一个预填充请求构造许多这样的搭便车批次，“最大化可搭便车解码的覆盖范围。”

额外收益：这些批次“均匀的算力设计缓解了”流水线并行中“微批次之间的不平衡”，“显著减少流水线气泡” — 在 GPT-3 上气泡减少 6.29×。

### DistServe — 分离（不同 GPU）

SARATHI 在一个 GPU 上*交织*；DistServe *分离*到不同 GPU：

- 预填充与解码运行在**独立的 GPU 池**上，因此大预填充不会拖延解码（无干扰）。
- 给定应用的 TTFT 与 TPOT 需求，DistServe“**为每个阶段量身定制地协同优化资源分配与并行策略**” — 例如预填充（计算受限）获得更多张量并行 GPU；解码（内存带宽受限）获得不同配置。
- “依据服务集群的带宽放置这两个阶段，以最小化分离带来的通信” — KV cache 必须从预填充 GPU 传输到解码 GPU，因此放置需尊重网络拓扑。

结果是“goodput（有效吞吐）”优化：在 TTFT 和 TPOT 两个约束*之内*可服务的最大请求速率。通过不耦合两个阶段，每个阶段都可以针对各自的延迟目标来配置规模。

## SARATHI 与 DistServe — 何时用哪个

| 方面 | SARATHI（交织） | DistServe（分离） |
|---|---|---|
| GPU 使用 | 同一 GPU | 不同 GPU 池 |
| KV 传输 | 无（同一 GPU） | 预填充→解码 KV 经网络传输 |
| 最适合 | 中等规模、网络受限 | 大规模、延迟关键、能负担额外 GPU |
| SLO 灵活性 | 交织式折中 | 按阶段优化 |

实践中，现代框架（vLLM、SGLang、TensorRT-LLM）将**分块预填充**（SARATHI 的想法）实现为默认的同 GPU 调度器；DistServe 式分离用于大规模部署场景，其中额外 GPU 成本由 SLO 需求所证明合理。二者是同一设计轴上互补的点。

## 在课程中的位置

- 这是 PagedAttention（5.1，内存布局）之上、应用之下的**调度层**。vLLM/SGLang 组合三者：PagedAttention 管理 cache，连续批处理 + 分块预填充（SARATHI）调度请求，RadixAttention（5.2）共享前缀。
- 预填充/解码的区分是自回归解码（1.0）固有的；这些技术是架构所造成不对称性的系统级解答。
- “解码是内存带宽受限的”这一事实*正是*第二阶段 KV cache 压缩（GQA、MLA、MSA）对服务重要的原因：更小的 cache 意味着解码读取更少内存，缩小算力/带宽差距。

## 复现/验证说明

- SARATHI 的吞吐增益在各模型/硬件上可复现；分块预填充现已是 vLLM/SGLang 的标准特性（可通过开关验证）。
- DistServe 的 goodput 增益依赖架构（需要一个带预填充/解码分离的集群）；它所消除的干扰有充分记录。
- “解码是内存带宽受限的”这一刻画是跨 GPU 世代的稳健经验事实。

## 本仓库中的相关内容

- 调度器所管理的 cache：[vLLM/PagedAttention (5.1)](../01-vllm-pagedattention/)。
- 内存布局共享层：[SGLang/RadixAttention (5.2)](../02-sglang-radixattention/)。
- 解码为何内存带宽受限（KV cache）：[Transformer 结构 (1.0)](../../01-foundations/02-transformer-anatomy/)。
