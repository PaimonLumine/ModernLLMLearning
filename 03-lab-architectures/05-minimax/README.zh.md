# MiniMax — MiniMax-01（闪电注意力），MiniMax-M3（MSA），MiniMax-M4（MSA2）

> **模块 3.5 ⭐** · MiniMax 的三代旗舰模型走上了长上下文效率的三条*不同*路线。**MiniMax-01**（2025）采用**闪电注意力（Lightning Attention）**（一种线性注意力 + softmax 混合）实现 `O(T)` 计算。**MiniMax-M3**（2026）转向 **MiniMax 稀疏注意力（MiniMax Sparse Attention，MSA）**——一种基于 GQA 之上的*分块稀疏*注意力，带有一个为每个分组选择 top-k KV 块的索引分支（Index Branch）。**MiniMax-M4**（2026）把 MSA 扩展为 **MSA2**：共享 KV 的 MQA、16-token 块、压缩多头索引器，以及索引器*前瞻*（lookahead）；再加上 **MFlashKV** 的 SSD 卸载与"先横向扩展、再纵向收敛"的 RL 配方。这一序列很有教益：MiniMax 先尝试线性注意力，M3 转向稀疏 softmax，M4 则把稀疏注意力做成与硬件协同设计。

**论文（本地位于 `./papers/`）：**
- MiniMax — *MiniMax-01: Scaling Foundation Models with Lightning Attention*, 2025。
  ArXiv [2501.08313](https://arxiv.org/abs/2501.08313)
  本地：[`papers/minimax2025-minimax-01-scaling-foundation-models-with-lightning-attention.pdf`](./papers/minimax2025-minimax-01-scaling-foundation-models-with-lightning-attention.pdf)
- MiniMax — *MiniMax Sparse Attention*, 2026。ArXiv
  [2606.13392](https://arxiv.org/abs/2606.13392)
  本地：[`papers/minimax2026-minimax-sparse-attention.pdf`](./papers/minimax2026-minimax-sparse-attention.pdf)
  *（该论文描述了 MSA，即已发布 MiniMax-M3 模型中的注意力机制；据摘要，"一个由 MSA 驱动的生产级原生多模态模型已在 huggingface.co/MiniMaxAI/MiniMax-M3 公开发布"。arXiv 上没有单独的 "MiniMax-M3 技术报告"——MSA 即 M3 架构的已发表论文。）*
- MiniMax — *MiniMax-M4: Scaling Model Intelligence Under Compute Constraints*, 2026。
  技术报告（PDF 上未印 arXiv ID；以该 PDF 作为一手来源）。
  本地：[`papers/minimax2026-minimax-m4-scaling-intelligence-under-compute-constraints.pdf`](./papers/minimax2026-minimax-m4-scaling-intelligence-under-compute-constraints.pdf)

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

---

## MiniMax-M4 — MSA2、MFlashKV 与 2.74T 规模上的 RL

> **来源。** MiniMax-M4 技术报告（78 页，撰写前已全文阅读；PDF 上未印 arXiv ID）。以下每项声明均归因于该报告。基准与吞吐数字为**实验室自述**，未经独立复现。

### 取得了什么（据报告）

- 一个**开放权重、原生多模态的 MoE**，具有 **2.74T 总参数、每 token 66B 激活参数、1M token 上下文窗口**。
- 报告声称 M4 "在六个核心 agentic 基准上刷新了开放权重的最优水平"（FrontierCode-AA 2.0、Code Arena WebDev、Agent Arena、Posttrain Bench v1.2、Finance Agent v2.1、Design Arena HTML），同时"接近前沿专有模型，并在某些领域超越它们"（图 1）。
- 效率方面的头条是硬件协同设计：在 **Huawei Ascend 950DT** 上，面对 **GB300 0.50× 的 HBM 容量/带宽与 0.13× 的 FP4 峰值算力**，报告测得**每芯片 1,589 tps、每用户 100 tps**，在其评测配置中与 GB300 同级模型相当，并击败所有 GB200 基线。（NVIDIA 对比数据由报告取自 SemiAnalysis InferenceX。）
- 训练被表述为跨异构加速器（包括中国芯片 Zhenwu M890、Ascend 950DT）的**模型–系统–硬件协同设计**，而非单一厂商集群。

### MSA2 — 相对 MSA 的四项改动

M4 **在所有注意力层使用 MiniMax Sparse Attention 2（MSA2）**。它保留 MSA 的双分支设计——轻量**索引分支（Index Branch）**为每个查询选择 top-k KV 块，**主分支（Main Branch）**仅在被选中的 token 上计算精确 softmax 注意力——并改动了四点：

1. **共享 KV 的 MQA 与免旋转 value。** 主分支使用 **128 个查询头共享 1 个 KV 头**（`H_q=128`，`H_kv=1`），每层为 key 与 value 缓存一个共享向量 `c_j ∈ ℝ^256`。RoPE 只施加在 **256 维中的 64 维**；value 取**非旋转的 192 维子空间** `c_N`，而 key 保留完整的 256 维向量 `[R_j c_R ; c_N]`。
   - 为何 value 要免旋转：若 value 复用旋转后的向量，注意力输出会继承绝对位置。DeepSeek-V4 用 VO-RoPE（对输出旋转子空间做逆旋转）抵消这一项，但报告认为该抵消只在精确算术下成立——BF16/FP8 中间表示遇到离群通道时会产生不可逆的舍入误差，在自关注位置（`j=i`）尤其严重。把 `v` 限制在非旋转维度，就完全避免了逆旋转，同时保留完整的 key。
   - 效果：**每 token KV footprint 比 MSA 小 4×**，且内核算术强度大幅提升（128 个查询头摊销每次 KV 读取）。
2. **细粒度块稀疏注意力。** 上下文被切成 **`B_k=16` 个 token** 的连续块，每个查询选择 **`k=128` 个块**，保持 **2,048 token 的注意力预算**。MSA 使用大块（`B_k=128`，`k=16`）；MSA2 的共享 KV MQA 使计算密度不再依赖块大小，因此可以用**细 8× 的选择粒度**捕捉分散的相关 token。16-token 块还刻意对齐存储：在 256 头维、8-bit KV 下，一个块恰好是一个 **4 KiB SSD 页**。
3. **压缩多头索引器。** 128 个查询头共享同一个块选择，因此索引分支使用 **16 个索引查询头**与**单个共享索引 key 头**（`d_I=128`）。每 **4 个连续索引 key** 由一个可学习的逐层查询（softmax 加权和）池化为一个代表 key，把索引器计算与索引 key 缓存都削减 **4×**。块的分数取索引头与压缩窗口上的最大点积；第一个块与查询附近的局部块始终包含在内。索引分支与主干解耦，并用 KL 损失训练：让每个索引头对齐其 **8 个查询头**分组的平均注意力分布。
4. **索引器前瞻（lookahead）。** 为把索引打分与 KV 块传输移出解码关键路径，MSA2 在层 **`n−2`** 计算层 `n` 的块选择，读取的是 MoE 前的残差流 `x'_{n−2}`。这为索引计算提供了**两个 MoE 块加一个注意力块**的调度窗口，使其与专家并行通信重叠，并异步地从 host 内存或 SSD 预取被选中的 KV。前两层仍在关键路径上用自己的输入做选择。

报告测量了 MSA2 相对 MSA 的注意力内核吞吐（仅注意力内核，不含索引器与 TopK）：**BF16 前向 3.98×、BF16 反向 1.54×、FP8 预填充 4.48×、FP8 解码 8.00×**。

### MFlashKV — 把 KV 缓存放到 SSD

即使 KV 表示很紧凑，对长程 agent 仍不够：多轮会话必须保留完整历史，而稀疏选择又不断变化。**MFlashKV** 是报告给出的模型–存储协同设计：

- 完整历史存放在**本地或远程 SSD**；HBM 只保留活跃会话的压缩索引、固定的 sink/局部块，以及历史 KV 的缓存。
- MSA2 的**前瞻选择会在目标层注意力之前规划读取**：规划器对查询位置间的选择去重、解析缓存命中，并为缺失的历史块预留 HBM 槽位。预填充阶段的选择会预热解码缓存。
- **GPU 驱动的异步 I/O** 路径包含一个提交内核（发出计划读取后立即返回）与一个独立的完成内核（校验完成并在预留 HBM 槽位建立可见性）——没有常驻的 I/O 轮询内核。读取与前序计算重叠；只有所有被选块就绪后才开始注意力。
- 由于 16-token 块页对齐，SSD 读取不会产生读放大。报告把完整的缓存管理策略与 I/O 协议细节留给配套的 **MFlashKV** 论文。

### M4 技术栈的其余部分（据报告）

- **视觉。** **631M 参数、32 层 MiniMax ViT**，使用 **3D RoPE**（时间/高/宽轴各 26 个旋转维）、`2×14×14` 时空 patch、编码器输入的**2 帧时间合并**与输出的 **2×2 空间合并**：图像 **4×**、视频帧对 **8×** 的 token 缩减。ViT 从预训练一开始就与 LLM 联合训练。
- **MoE。** 68 层（前 4 层为稠密），hidden size **7,168**；每个 MoE 层有 **384 个路由专家、top-4 路由 + 1 个共享专家**，专家中间维 **5,120**。负载均衡**按模态分离**：文本 token 使用基于偏置的有状态均衡，视觉 token 使用**块级 expert-choice 路由**，避免视觉 token 相似性造成专家热点并防止因果泄漏。
- **优化器。** 除 embedding、LM head 与 ViT 外，所有二维矩阵参数使用 **Muon**（其余用 AdamW）。报告把更新缩放适配为 `0.2·√max(m,n)`，在语义边界处切分 QKV/MLP/MTP 矩阵，把 Muon 与逐头 **QK-Norm** 结合，并引入 **10 步 Newton–Schulz 调度**，把小至 `10⁻⁵` 的奇异值映射到接近 1。
- **量化感知训练（QAT）。** 从 1M-token 中训练阶段开始，贯穿 SFT 与 RL：路由专家线性层使用块缩放 **FP4**，注意力投影与共享专家线性层使用 **FP8**，索引器查询/key 使用 **FP4**。训练前向、RL rollout 与部署共享同一量化方案。
- **草稿模型。** 先与主模型联合训练一个 MTP 模块，再替换为**五层稠密 DSpark 草稿模型**，从 1M 上下文阶段一直训练到后训练结束。遵循 DeepSeek-V4.1-Flash 的做法，DSpark 损失的梯度**不**回传到主模型。
- **位置编码。** 文本与视觉 token 统一使用 1D RoPE，并用 **YaRN** 扩展；M4 省略了 YaRN 的注意力温度缩放，因为 MSA2 选中的 token 数不随序列长度增长。

### 训练配方 — 先横向扩展，再纵向收敛

- **预训练**在 24K 上下文上进行，语料为多模态（网页、书籍、论文、PDF、代码、视频、领域特定视觉数据），并做图像感知的过滤/去重/相关性打分。
- **中训练**分三阶段：上下文 **24K → 192K → 1M**，大规模引入 agentic 轨迹，然后在一个以轨迹为主的混合数据上做 **SFT**。报告称中训练与 RL 分别消耗预训练算力预算的 **20% 与 21%**，训练全程无 loss spike。
- **后训练**采用**先横向扩展、再纵向收敛**的策略：
  - **横向扩展：** 跨多个集群并行训练 **28 个领域专用 RL 专家**，覆盖 coding、cowork、computer-use、design、RSI、cyber 等。
  - **纵向收敛：** 通过**多教师同策略蒸馏（MOPD）**把它们合并成一个模型。学生在策略上采样轨迹；对应领域专家在相同上下文下为*同一批* token 打分；被裁剪的专家–学生 log-prob 差作为稠密 token 级优势，用 CISPO 优化。无需专家 rollout，也无需物化全词表 logits。为稳定 MOPD，报告把 Muon 动量系数从 `0.95` 降到 `0.80`（实测 100 步噪声位移比 `0.464×`，预测为 `0.466×`）。
  - **数据：** **MSynth** 把可验证任务合成为 Harbor 格式的标准 **`(Query, World, Verifier)`** 三元组，并用 **Mill** 的 `Author → Solver → Reviewer` 循环降低假阴性与 reward hacking 导致的假阳性。三条定向流水线分别挖掘弱能力类别、线上失败模式，以及用户主动提供的 workspace 快照。
  - **基础设施：** **Forge** 负责百万 token 多轮 rollout、28 个专家、原地 prefill/decode 热切换、Fast MegaEngine 长尾解码，以及基于增量的专家热切换。M4 被训练为在 **五个显式推理努力等级**（`low`、`medium`、`high`、`xhigh`、`max`）下工作。

### 架构对比（M3 → M4）

| 方面 | **MiniMax-M3（2026）** | **MiniMax-M4（2026）** |
|---|---|---|
| 注意力 | MSA：GQA 上的块稀疏 softmax；索引分支按 GQA 分组选择 | **MSA2**：双分支块稀疏，改为**共享 KV 的 MQA**（128 Q : 1 KV） |
| 块 / 预算 | 大块（`B_k=128`，`k=16`） | **`B_k=16`，`k=128`**（2,048 token 预算，粒度细 8×） |
| KV 表示 | 每个分组各自的 GQA KV | **每层一个共享 256 维向量；value 使用 192 个非旋转维** |
| 索引器 | 分组特定选择 | **16 个索引头、4× key 压缩、`n−2` 索引器前瞻** |
| KV 存储 | HBM | **MFlashKV：历史放在 SSD/host，GPU 驱动异步 I/O** |
| 规模 | 109B（MSA 论文的测试模型） | **2.74T 总参 / 66B 激活**，1M 上下文 |
| 多模态 | 原生多模态 | **原生多模态**（631M ViT、3D RoPE、4×/8× token 压缩） |
| 优化 | — | **Muon + QK-Norm + 10 步 Newton–Schulz** |
| 精度 | — | **QAT：路由专家 FP4、注意力/共享专家 FP8** |
| 后训练 | — | **28 个领域 RL 专家 → MOPD 合并** |

### 在课程中的位置

M4 是 2026 年**稀疏注意力 + KV 压缩 + 服务协同设计** convergence 最清晰的例子。它与以下并列：

- **DeepSeek-V4.1-Flash（3.1）**——同样沿层维度压缩 KV（CSA2 跨层复用）并推进 FP4 KV 缓存，但走的是因果编码器–解码器路线，而非 MSA2。
- **Qwen4（3.3）**——同样把廉价注意力（Gated DeltaNet）与稀疏注意力（Qwen Sparse Attention）混合，并加入 n-gram embedding。
- **DeepSeek-V4（3.1）**——MSA2 明确把其内核与 V4-Pro 的 CSA、V4 的 VO-RoPE value 处理做了对比。

2026 年的模式已不只是"把注意力做稀疏"，而是**让稀疏模式与内存层次协同设计**：块大小按 SSD 页选择，索引前瞻用来隐藏预取延迟，KV 精度按 HBM 容量选择，RL 基础设施用来持续为 2.7T 模型的后训练供给可验证任务。

### 复现 / 验证说明

- M4 被描述为**开放权重**；报告未印 arXiv ID，故本模块把 PDF 作为一手来源（而非经 arXiv 摘要验证的论文）。
- 吞吐声明与**硬件和配置强相关**（Ascend 950DT、Zhenwu M890）。NVIDIA 同级数字由报告取自 SemiAnalysis InferenceX，并非 MiniMax 实测。
- 报告的局限性部分相当坦率：与前沿专有模型仍有差距；推理努力/token 分配仍不完美；真实计算机使用在常规任务上比人工操作更慢；代码驱动的 3D/视频真实感有限；科学能力覆盖尚早；以及**专家合并并不总能达到最佳专家的性能或 token 效率**。
- MSA2 的质量声明（稀疏选择保持长上下文检索）为实验室自述；报告指出稀疏注意力的选择误差与近似 replay 仍是需要进一步刻画的鲁棒性边界（与 DeepSeek 对 CSA2 提出的告诫相同）。

## 为何重要 / 遗产

- **线性注意力的生产规模证明。**线性注意力多年来"前景看好但尚不到位"；MiniMax-01 表明它能在具备数百万 token 上下文的前沿级模型中落地。这在规模上验证了更广义的混合论题（2.6）。
- **线性注意力 ≈ SSM ≈ 线性 RNN——统一。**认识到线性注意力、选择性 SSM（Mamba）与线性 RNN（RWKV）是同一族的不同侧面，是 2024 年的一次智识整合。因此 MiniMax-01（线性注意力）与 Nemotron-H（Mamba）实为*同一架构思路*，只是内核不同。
- **"以线性为主 + 周期性 softmax"模板**如今已成为可辨识的 2025 设计模式，为 MiniMax-01、Nemotron-H、GLM-4.5（部分）和 Jamba 共享。若某 2025 模型宣称"线性注意力"或"混合"且上下文极长，多半即此家族。
- **M4 表明高效注意力如今是内存层次问题，而不只是 FLOP 计数问题。** MSA2 的 16-token 块按 4 KiB SSD 页选择；索引器前瞻的存在是为了隐藏 SSD 预取延迟；MFlashKV 把冷历史留在 HBM 之外；QAT 让训练精度与服务时真正使用的 FP4/FP8 对齐。注意力数学与存储系统被放在一起设计——这是"用 FlashAttention 就行"的 2026 继任思路。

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
- M4 的 KV 压缩同类：[DeepSeek-V4.1-Flash (3.1)](../02-deepseek/)（CED + CSA2 + FP4 KV）与 [Qwen4 (3.3)](../04-qwen/)（Gated DeltaNet + Qwen Sparse Attention + n-gram embedding）。
