# SGLang — RadixAttention 与结构化 LM 程序

> **模块 5.2 ⭐** · SGLang 攻克*冗余计算*：当许多请求共享一个前缀（少样本示例、系统提示、
> 多轮对话历史、RAG 上下文）时，该前缀的 KV cache 会为每个请求重算。**RadixAttention** 将
> cache 组织为一棵共享前缀树（radix tree），使前缀只计算一次并被复用。SGLang 还为其搭配了
> 一个用于结构化多次调用 LM 程序的前端 DSL。

**论文：** Zheng, Yin, Xie, Sun, Huang, Yu, Cao, Kozyrakis, Stoica, Gonzalez, Barrett, Sheng —
*SGLang: Efficient Execution of Structured Language Model Programs*, 2023（2024 修订）。
**ArXiv:** [2312.07104](https://arxiv.org/abs/2312.07104)
**本地：** [`papers/zheng2023-sglang-efficient-execution-of-structured-language-model-programs.pdf`](./papers/zheng2023-sglang-efficient-execution-of-structured-language-model-programs.pdf)

> **来源：** [2312.07104](https://arxiv.org/abs/2312.07104) 的摘要，已完整阅读。

---

## TL;DR（据摘要）

LLM“日益被用于需要多次生成调用、高级提示技术、控制流以及结构化输入/输出的复杂任务”，但“缺乏用于编程和执行这些应用的高效系统。”SGLang 是“一个用于高效执行复杂语言模型程序的系统”，配备一个前端语言（用于生成与并行的原语）以及一个运行时，其“新颖优化”包括用于 KV cache 复用的 **RadixAttention** “以及用于更快结构化输出解码的压缩有限状态机。”结果：在 agent 控制、推理、少样本、JSON 解码、RAG 和多轮对话上，“相比最先进的推理系统吞吐提高达 **6.4×**”。

## 此前的问题

一个现代 LLM *应用*（一个 agent、一条 RAG 流水线、一个多轮聊天机器人）不是单次 `generate(prompt)` 调用 — 它是一个由许多共享上下文的调用组成的*程序*：

- 一个带有 5 个示例的少样本提示在所有查询间共享相同的示例前缀。
- 多轮对话在用户发送新消息时共享所有先前轮次的 KV cache。
- RAG 在针对相同文档的多个问题间共享检索到的上下文前缀。
- Agent 工作流在许多工具调用间共享系统提示 + 工具描述。

朴素地，每次调用都从头重算共享前缀的 KV cache — 纯粹的浪费。前缀是相同的，但系统并不知道这一点。SGLang 的观察：共享前缀的 KV cache 应当**被复用，而非被重算**。

## 工作原理（据摘要）

### RadixAttention — 把 KV cache 当作基数树

**基数树（radix tree，又称压缩 trie）** 按字符串的共享前缀存储字符串：公共前缀只存储一次，分支仅在字符串不同处分叉。SGLang 将此应用于 KV cache：

- 每个请求的 KV cache 是**token 序列基数树**中的一条路径。
- 当新请求到达时，SGLang 遍历树以找到已缓存的最长匹配前缀；该前缀的 KV 被**复用**（零重算）。
- 只有分叉的后缀需要新的预填充计算。
- 该树以 LRU 驱逐管理 — 当需要内存时释放旧分支。

因此，如果 100 个请求共享一个 4k-token 的系统提示，该提示的 KV cache 只计算*一次*并被复用 100 次 — 对该提示而言前缀预填充 FLOPs 减少 100×。摘要将此表述为“KV cache 复用”，即核心运行时优化。

### 前端 DSL

SGLang 还提供了一个**前端语言**，带有“用于生成与并行控制的原语”。这让你可以声明式地编写一个多次调用的 LM 程序（例如“并行生成 5 条推理分支，挑出最佳”），而运行时可以跨调用优化 — 例如调度并行分支以共享前缀 KV，或融合它们的 attention。这就是“结构化语言模型程序”部分：程序结构对运行时可见，因此它可以全局优化而非逐调用优化。

### 用于结构化输出的压缩有限状态机

对于**结构化输出**（JSON、正则约束生成），SGLang 使用“压缩有限状态机” — 它将输出文法编译成一个 FSM 并压缩之，使逐 token 的掩码（只强制合法 token）更廉价。这加速了受约束解码，否则它会很慢，因为每一步都必须将模型的 logits 与文法允许的 token 取交集。

## 在课程中的位置

- RadixAttention 与 PagedAttention（5.1）**互补**：PagedAttention 管理*内存布局*（一个请求的 cache 内无浪费）；RadixAttention 管理*内容共享*（跨共享前缀的请求无重算）。生产系统两者并用 — SGLang 的运行时构建于分页 KV 原语之上并添加基数树共享层。
- **共享前缀**场景正是长上下文 + 少样本 + RAG 工作负载所产生的，因此 RadixAttention 的增益与第三阶段的长上下文架构叠加放大。
- SGLang 使用 **FlashInfer**（5.5）作为其 attention 内核后端 — FlashInfer 提供的可组合块稀疏格式正是使基数树的非连续 KV 布局能够高效 attend 的原因。

## 复现/验证说明

- 6.4× 的吞吐数字依赖任务（在重度前缀共享的工作负载上增益最大，如少样本和多轮）；请在你的工作负载上复现。
- RadixAttention 的复用收益可由构造验证（它是一个缓存命中论证）。
- SGLang 是开源且被广泛部署的；基数树 KV 管理是相对原生 vLLM 的核心差异化优势。

## 本仓库中的相关内容

- RadixAttention 所基于的内存布局层：[vLLM/PagedAttention (5.1)](../01-vllm-pagedattention/)。
- 非连续 KV 的内核：[FlashInfer (5.5)](../05-attention-kernels/)。
- 产生共享前缀的工作负载：[RAG/上下文学习 (1.3)](../../01-foundations/04-gpt-family/)、
  长上下文模型（第三阶段）。
