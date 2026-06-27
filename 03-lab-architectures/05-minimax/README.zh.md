# MiniMax — MiniMax-01（闪电注意力），MiniMax-M3（稀疏注意力）

> **模块 3.5 ⭐** · MiniMax 的两代旗舰模型走上了长上下文效率的两条*不同*路线。**MiniMax-01**（2025）采用**闪电注意力（Lightning Attention）**（一种线性注意力 + softmax 混合）实现 `O(T)` 计算。**MiniMax-M3**（2026）转向 **MiniMax 稀疏注意力（MiniMax Sparse Attention，MSA）**——一种基于 GQA 之上的*分块稀疏*注意力，带有一个为每个分组选择 top-k KV 块的索引分支（Index Branch）。这一转向本身就很有教益：MiniMax 先尝试了线性注意力，随后在 M3 中转向了稀疏 softmax 注意力。

**论文（本地位于 `./papers/`）：**
- MiniMax — *MiniMax-01: Scaling Foundation Models with Lightning Attention*, 2025。
  ArXiv [2501.08313](https://arxiv.org/abs/2501.08313)
  本地：[`papers/minimax2025-minimax-01-scaling-foundation-models-with-lightning-attention.pdf`](./papers/minimax2025-minimax-01-scaling-foundation-models-with-lightning-attention.pdf)
- MiniMax — *MiniMax Sparse Attention*, 2026。ArXiv
  [2606.13392](https://arxiv.org/abs/2606.13392)
  本地：[`papers/minimax2026-minimax-sparse-attention.pdf`](./papers/minimax2026-minimax-sparse-attention.pdf)
  *（该论文描述了 MSA，即已发布 MiniMax-M3 模型中的注意力机制；据摘要，"一个由 MSA 驱动的生产级原生多模态模型已在 huggingface.co/MiniMaxAI/MiniMax-M3 公开发布"。arXiv 上没有单独的 "MiniMax-M3 技术报告"——MSA 即 M3 架构的已发表论文。）*

**示意图：** [`minimax-lightning-attention.svg`](../../assets/svg/minimax-lightning-attention.svg)

---

## TL;DR

Softmax 注意力（1.1）即 `softmax(QKᵀ)V`——`T×T` 矩阵是内禀的。**线性注意力（linear attention）**将其改写为 `φ(Q)·(φ(K)ᵀ·V)`；由于矩阵乘法具有*结合律*，可以把内层项 `φ(K)ᵀ·V` 作为固定大小 `d×d` 的**运行循环状态**计算，再用每个查询去乘它。如此便不会形成任何 `T×T` 矩阵 → 计算量为 `O(T·d²)`（对 `T` 线性），解码内存为 `O(d²)`（固定，无增长的 KV 缓存）。**闪电注意力**是 MiniMax 为此实现的高效硬件分块内核。MiniMax-01 在每 8 个注意力层中有 7 个使用它，另 1 个为 softmax 注意力层用于精确检索，整体为 456B 总参 / 45.9B 激活的 MoE。结果：能够低成本地处理 **1M–4M token 上下文**，而纯 Transformer 在此将不经济。

## 之前的问题 / 取得了什么

线性注意力及线性化注意力变体（Katharopoulos 2020、Performer、RWKV）已存在多年，但在语言质量上始终不及 softmax 注意力——`φ` 核丢失了 softmax 那种尖锐、依赖数据的加权。混合思路（线性与 softmax 交错，2.6）已由 Jamba 等在小规模上验证。MiniMax-01 的贡献在于证明这在**旗舰规模**（456B MoE、1M+ 上下文、与同级 Transformer 竞争力相当）下可行，并配以一种*特定、快速*的线性注意力内核（闪电注意力）。

这之所以重要，是因为长上下文恰是 softmax 注意力二次方壁垒咬得最狠之处，也正是固定状态的线性替代方案收益最大的地方。

## 工作原理

### 线性注意力——结合律技巧

Softmax 注意力：
$$O = \text{softmax}(QK^\top / \sqrt{d}) \cdot V$$
这*必须*先形成 `S = QKᵀ ∈ ℝ^{T×T}`，因为 softmax 是对 `S` 逐行做的。

线性注意力**用核特征映射 `φ` 替换 softmax**：
$$O = \phi(Q) \cdot (\phi(K)^\top V)$$

这里没有逐行非线性把各 token 绑在一起——只是三个矩阵乘积。而由于矩阵乘法具有**结合律**，可以自行选择分组方式：

$$\underbrace{(\phi(Q) \cdot \phi(K)^\top)}_{T \times T,\ \text{don't do this}} \cdot V
\quad\longleftrightarrow\quad
\phi(Q) \cdot \underbrace{(\phi(K)^\top \cdot V)}_{d \times d,\ \text{fixed size}}$$

计算**右**侧分组：维护一个运行状态 `S_t = S_{t-1} + φ(k_t)·v_tᵀ`（大小 `d×d`，固定——*不随 `T` 增长*），则每个输出为 `o_t = φ(q_t)·S_t`。不存在 `T×T` 矩阵。计算量为 `O(T·d²)`（对 `T` 线性），解码内存为 `O(d²)`（固定——*无 KV 缓存*）。

这在结构上与循环状态空间模型（2.6）完全相同——事实上线性注意力与 SSM 现在被理解为同一族（"线性 RNN"视角）。差别只在于切入角度与内核。

### `φ` 核——你丢失了什么

Softmax 的 `exp(·)` 正是使注意力尖锐且依赖内容的关键：一个查询会强烈地关注其最匹配的键。用廉价的 `φ`（如 `elu(x)+1`，或每个头学习一个特征映射）替换 `exp` 会丢失这种尖锐性——"注意力"退化为一种被特征映射调制的、近乎均匀的软加权平均。逐层质量随之下降。

这*正是*纯线性注意力在检索任务上输给 softmax 的原因，也*正是* MiniMax-01 采用混合方案的原因：用线性注意力承担廉价的主体部分（长程混合，此处精确的注意力模式不那么重要），并在每第 8 个位置插入一个 softmax 注意力层以提供精确召回路径。

### 闪电注意力——内核

朴素的线性注意力递推是串行的。闪电注意力是一个**分块、硬件高效**的内核（类似 FlashAttention 的分块，2.4），它：
- 将循环状态 `S` 保留在 SRAM 中，
- 把 `φ` 投影与状态更新融合进一个内核，
- 在训练时采用分块 / 前缀扫描形式以沿 `T` 并行化。

这使得线性注意力训练吞吐接近 FlashAttention，解码为固定内存成本。没有这个内核，线性注意力虽有渐近优势但在实践中太慢——内核正是使该思路可部署的贡献所在。

### MiniMax-01 的混合布局

（据报告）80 层的堆栈交错排列：

```
[Lightning Attn ×7] [Softmax Attn ×1]  repeated
```

因此 7/8 = 87.5% 的注意力层为线性（廉价、固定内存），1/8 = 12.5% 为 softmax（精确、带 KV 缓存）。再配合 MoE FFN（2.5），模型为 456B 总参 / 45.9B 激活。这与 Nemotron-H（3.4，基于 SSM）和 GLM-4.5（3.6）是同一"以线性为主 + 周期性 softmax"模板；MiniMax 的区分性选择具体在于*线性注意力*（而非 Mamba 的选择性 SSM）。

### 这对长上下文为何重要

在 `T = 1M` 时：
- 纯 softmax Transformer：`T×T` 为 `10¹²` 个元素（FlashAttention 有所帮助，但计算量仍为 `O(T²)`），KV 缓存约为数百 GB。
- MiniMax-01：87.5% 的层为 `O(T)` 计算且固定 `O(d²)` 内存；仅 12.5% 的 softmax 层携带 KV 缓存。该模型真正能*服务*百万 token 上下文。

## 架构对比

| 方面 | Softmax-Transformer（如 Llama-3） | **MiniMax-01** |
|---|---|---|
| 注意力 | softmax（GQA），所有层 | **Lightning（线性）×7 + softmax ×1，每 8 层一组** |
| 计算（每注意力层） | `O(T²·d)` | `O(T·d²)`（线性层） |
| 解码内存 | `O(T)` KV 缓存（所有层） | `O(d²)` 固定（线性）+ `O(T)`（仅 softmax，12.5%） |
| FFN | 稠密 / MoE | MoE（共享 + 路由，2.5） |
| 支持的上下文 | 128k 典型 | **1M–4M** |
| 总量 / 激活 | （不一） | 456B / 45.9B |

---

## MiniMax-M3 — MiniMax 稀疏注意力（MSA）

> 来源：[2606.13392](https://arxiv.org/abs/2606.13392) 的摘要（撰写前已全文阅读）。这是 M3 架构的已发表论文；据摘要，M3 模型本身发布于 `huggingface.co/MiniMaxAI/MiniMax-M3`。

### 转向（M3 为何在架构上重要）

上面的 MiniMax-01 押注**线性注意力**（闪电注意力）以换取 `O(T)` 计算。**M3 转向分块稀疏 softmax 注意力（MSA）**——高效注意力设计空间中的另一个点。MiniMax-01 替换的是注意力*内核*（用线性而非 softmax），而 M3 保留 softmax 注意力但使其**稀疏**（只关注被选中的块）。目标相同（廉价长上下文），机制不同，而这一转向本身就是一个数据点：线性注意力存在权衡（参见 2.6——较弱的精确召回），稀疏 softmax 或许可避免。

### 取得了什么（据摘要）

- MSA 是"一种建立在分组查询注意力（Grouped Query Attention，GQA）之上的分块稀疏注意力"——即它在 GQA 基座（2.4）之上叠加稀疏性，把两个效率维度组合起来。
- 具体效率："在一个具有原生多模态训练的 109B 参数模型上，MSA 与 GQA 表现相当，同时在 1M 上下文下将每 token 注意力计算量降低 28.4×。"
- 配合协同设计的内核："在 H800 上实现 14.2× 预填充和 7.6× 解码 wall-clock 加速。"
- 已发布的 MiniMax-M3 是"一个生产级原生多模态模型"。
- 推理内核开源于 `github.com/MiniMax-AI/MSA`。

### 工作原理（据摘要）

MSA 采用**双分支**设计：

1. **索引分支（Index Branch）**——"一个轻量级索引分支对键值块打分，并为每个 GQA 分组独立选择一个 Top-k 子集，从而在保持高效块级执行的同时实现分组特定的稀疏检索。"即：一个小型打分器考察 KV 块，并*按 GQA 分组*选出对此查询重要的块。不同的 GQA 分组可选择不同的块——"分组特定的稀疏检索"——这比单一共享稀疏模式更细粒度。
2. **主分支（Main Branch）**——"随后仅在被选中的块上执行精确块稀疏注意力。"即实际的注意力计算是标准 softmax 注意力，但被限制在索引分支选中的块上。"精确"很关键：在被选中的块内，注意力是完整的（无近似），故检索质量得以保留——稀疏的只是*关注哪些块*。

摘要强调了一种设计哲学："MSA 围绕简洁与可扩展性原则设计，刻意精简，使其能够在广泛的 GPU 范围上高效部署。"以及内核协同设计："无 exp 的 Top-k 选择与 KV-outer 稀疏注意力，以提升块粒度访问下的张量核利用率。""无 exp 的 Top-k"意味着索引分支在其选择中避免指数运算（softmax）——很可能是线性/点积打分器——以提升内核效率；"KV-outer"是稀疏注意力矩阵乘法的一种内存布局选择。

### 架构对比（MiniMax-01 → M3）

| 方面 | MiniMax-01（2025） | **MiniMax-M3（2026）** |
|---|---|---|
| 高效注意力机制 | **闪电注意力**（线性注意力）+ softmax 混合 | **MSA**（分块*稀疏 softmax*） |
| 基座 | 定制线性注意力 + MLA | **GQA**（标准）+ 之上稀疏选择 |
| 稀疏类型 | 无（线性 = 完整但压缩状态） | **块稀疏**（每分组 top-k KV 块） |
| 检索质量 | 较弱（线性注意力局限，2.6） | **被选中块内精确** |
| 1M 上下文下报告的加速 | 6× 解码（对完整 MLA） | **28.4× 计算，7.6× 解码 wall-clock（对 GQA）** |
| 多模态 | 文本 | **原生多模态** |

### 在课程中的位置

M3 是 MiniMax 在 2026 **稀疏注意力**浪潮中提出的方案（区别于 2025 线性/混合注意力浪潮）。它与以下并列：
- **DeepSeek-V4 的 CSA+HCA**（3.1）——同样是为 1M 上下文的稀疏/压缩注意力混合。
- **DeepSeek-V3.2 的 DSA**（3.1）——更早的稀疏注意力方案。

2026 的模式：**分块稀疏 softmax 注意力**（在要紧处保留精确注意力，跳过不要紧的块）正在取代 2025 对线性注意力的押注，以应对百万 token 上下文。MSA 的"索引分支选块、主分支精确关注"是这一模式的干净、可部署实例，而 MiniMax 从线性（M-01）到稀疏（M3）的转向是该转变在同一实验室内最清晰的证据。

## 为何重要 / 遗产

- **线性注意力的生产规模证明。**线性注意力多年来"前景看好但尚不到位"；MiniMax-01 表明它能在具备数百万 token 上下文的前沿级模型中落地。这在规模上验证了更广义的混合论题（2.6）。
- **线性注意力 ≈ SSM ≈ 线性 RNN——统一。**认识到线性注意力、选择性 SSM（Mamba）与线性 RNN（RWKV）是同一族的不同侧面，是 2024 年的一次智识整合。因此 MiniMax-01（线性注意力）与 Nemotron-H（Mamba）实为*同一架构思路*，只是内核不同。
- **"以线性为主 + 周期性 softmax"模板**如今已成为可辨识的 2025 设计模式，为 MiniMax-01、Nemotron-H、GLM-4.5（部分）和 Jamba 共享。若某 2025 模型宣称"线性注意力"或"混合"且上下文极长，多半即此家族。

## 复现 / 验证说明

- MiniMax-01（Text-01）为**开放权重**；能力与长上下文声明可直接验证。4M 上下文声明最为激进——在依赖它之前，先在自己的大海捞针工作负载上验证。
- 线性注意力相对 softmax 的逐层质量下降在消融中可复现；混合方案通过周期性 softmax 层恢复质量亦可复现。具体的 7:1 比例是调参配方，而非通用最优。
- 闪电注意力的速度声明与硬件相关；渐近的 `O(T)` 优势是真实的，但在实用 `T` 下常数因子不可忽视。

## 图示

- [`minimax-lightning-attention.svg`](../../assets/svg/minimax-lightning-attention.svg)——softmax 与线性注意力（结合律技巧）、`φ` 核、闪电注意力内核说明，以及混合堆栈布局。

## 本仓库中的相关内容

- 混合家族：[Mamba/SSM (2.6)](../../02-architecture-innovations/06-alternative-architectures/)、[Nemotron-H (3.4)](../03-nvidia/)、[GLM-4.5 (3.6)](../06-glm/)。
- 它所线性化的注意力：[Attention (1.1)](../../01-foundations/01-attention-is-all-you-need/)、[FlashAttention (2.4)](../../02-architecture-innovations/03-attention-efficiency/)。
- 与之搭配的 MoE FFN：[MoE (2.5)](../../02-architecture-innovations/05-mixture-of-experts/)。
