# 替代架构 —— Mamba / 选择性状态空间模型

> **模块 2.6** · 自 2017 年以来对注意力的首次严肃挑战。Mamba（2023）表明，一个循环的、**依赖输入的**状态空间模型能在 `O(T)` 计算量下在语言任务上匹敌 Transformer。到 2024 年结论已定：纯 SSM 在检索上落败，但 **SSM-注意力混合架构**具有竞争力，并已在 MiniMax-01、Nemotron-H、GLM-4.5、Jamba 中部署。

**论文：** Gu & Dao —— *Mamba: Linear-Time Sequence Modeling with Selective State Spaces*（Mamba：基于选择性状态空间的线性时间序列建模），2023。
**ArXiv：** [2312.00752](https://arxiv.org/abs/2312.00752)
**本地：** [`papers/gu2023-mamba-linear-time-sequence-modeling-with-selective-state-spaces.pdf`](./papers/gu2023-mamba-linear-time-sequence-modeling-with-selective-state-spaces.pdf)

![diagram](../../assets/svg/mamba-ssm.svg)

---

## TL;DR

**状态空间模型（SSM）**是一种递推：`h_t = A·h_{t-1} + B·x_t`，输出 `y_t = C·h_t`。全部历史被压缩进定长的状态 `h_t`，因此计算量为 `O(T·N)`（而非 `O(T²)`），解码内存为 `O(N)`（而非像 KV 缓存那样的 `O(T)`）。经典 SSM（S4，2021）将 `A, B, C` 设为可学习但与输入无关的参数 —— 它们擅长长程*信号建模*（音频、ECG），但在语言上无法与注意力抗衡。

**Mamba 的贡献**：让 `A, B` **依赖输入**（选择性）。模型现在能*逐 token 决定*是否向状态写入大量内容（选择性遗忘/记忆），正如注意力的 softmax 逐 token 决定看向哪里。这弥补了语言任务上的质量差距，同时保持 `O(T)` 计算量。2024 年以后的教训：纯 Mamba 在需要*精确*上下文检索的任务上仍会落败（此时注意力的稠密查找胜出），因此生产模型采用**混合**方式 —— 主要是 SSM 层，每第 `k` 个位置插入一个注意力层。

## 此前的问题

注意力（1.1）有两项随序列长度 `T` 增长的代价：

1. **计算量**：`T×T` 注意力矩阵带来 `O(T²·d)`。
2. **解码内存**：KV 缓存带来 `O(T)`（1.0、2.4）。

当 `T < 8k` 且使用 FlashAttention（2.4）时，这些都没问题。但随着对上下文长度的追求增长到 100k–1M，二次方的计算和线性的缓存成了瓶颈。RNN 拥有 `O(T)` 计算量和 `O(1)` 解码内存 —— *如果*你能让它和注意力一样好的话。Mamba 之前的 SSM（S4、S5、H3）做不到：它们的动力学与输入无关，因此无法实现注意力所擅长的"查看某个特定更早 token"的行为。

## 它取得了什么成果

- **Mamba-3B** 在语言建模困惑度（perplexity）和若干零样本（zero-shot）基准上匹敌了 3B Transformer，且为 `O(T)` 计算量和 `O(1)` 解码内存。
- 表明**选择性**是缺失的关键成分：依赖输入的动力学正是让 SSM 能在语言上与注意力抗衡的原因，而固定动力学的 SSM（S4）做不到。
- 确立了一种**硬件高效的并行扫描（parallel scan）**算法，使 Mamba 在 GPU 上训练与 FlashAttention 等价的 Transformer 一样快（递推通过前缀扫描（prefix-scan）并行化，而非顺序展开）。
- 催生了混合浪潮：**Jamba**（1 个 SSM : 7 个注意力）、**MiniMax-01**（3.5）、**Nemotron-H**（3.4）、**GLM-4.5**（3.6）、**Zamba** —— 全都将 Mamba 风格的 SSM 层与（稀疏）注意力交错。

## 工作原理

### 经典 SSM（连续 → 离散）

一个连续时间状态空间模型：

$$h'(t) = A\,h(t) + B\,x(t), \quad y(t) = C\,h(t)$$

以步长 `Δ` 离散化（零阶保持，zero-order hold）：`Ā = exp(ΔA)`，`B̄ = (ΔA)^{-1}(exp(ΔA) - I)·ΔB`，得到离散递推：

$$h_t = \bar{A}\,h_{t-1} + \bar{B}\,x_t, \quad y_t = C\,h_t$$

S4（2021）将 `A, B, C, Δ` 作为参数学习 —— 但它们对**每个输入 token 都相同**。问题就在于此：固定的 `A` 无法对逗号决定"全部遗忘"、对关键事实决定"努力记忆"。

### Mamba 的选择性

Mamba 让 `B, C, Δ`（以及经由 `Δ` 的 `Ā, B̄`）成为输入 `x_t` 的**函数**：

```
Δ_t = softplus(x_t · W_Δ)            ← 步长，依赖输入
B_t = x_t · W_B                       ← 依赖输入的写入投影
C_t = x_t · W_C                       ← 依赖输入的读取投影
Ā_t = exp(Δ_t · A)                    ← 状态转移现在依赖 x_t
B̄_t = Δ_t · B_t                       (简化的离散化)
h_t = Ā_t · h_{t-1} + B̄_t · x_t
y_t = C_t · h_t
```

现在模型可以：

- **选择性遗忘** —— 若 `Δ_t` 很小，`Ā_t ≈ I`，状态几乎不变（忽略该 token）。
- **选择性写入** —— 若 `Δ_t` 很大，`Ā_t ≈ 0`，状态被 `B̄_t·x_t` *替换*（重置为该 token 的内容）。
- **选择性读取** —— `C_t` 决定*读取状态的哪一部分*作为输出。

这在结构上类比于注意力的 softmax：注意力决定*看向哪里*（依赖输入）；Mamba 决定*记住什么*（依赖输入）。机制不同，但"依赖数据的路由"直觉相同（参见 SwiGLU 2.2、MoE 2.5）。

### 硬件效率：并行扫描

朴素的递推是顺序的 —— 在算出 `h_{t-1}` 之前无法计算 `h_t`。Mamba 使用**前缀扫描（prefix-scan）**算法（一种可结合、可并行化的归约）在 GPU 上以 `O(log T)` 个顺序步骤计算所有 `h_t`。结合算子融合（kernel fusion，在一个驻留 SRAM 的 kernel 中计算 `Δ, B, C, A, h, y`，FlashAttention 风格），Mamba 的训练吞吐量在相同参数量下匹敌甚至超过 Transformer + FlashAttention，并在长 `T` 下快得多。

### 为何纯 Mamba 在检索上仍会落败

注意力的 `T×T` 矩阵是一种*无损、可寻址*的查找：token `t` 能直接复制任意特定更早的 token。Mamba 的 `h_t` 是*压缩的、定长*的摘要：如果相关 token 被后续 token 覆盖（因为 `Δ` 很大），它就丢失了。在"大海捞针（needle-in-haystack）"检索或带许多示例的上下文学习（in-context learning）等任务上，注意力的精确查找胜出。

这就是**混合架构**占主导的原因：用 SSM 层（廉价、长程、压缩）承担模型的主体，并在每第 `k` 个位置（如 8 中取 1）插入一个注意力层以提供精确召回路径。注意力层是"内存寄存器"；SSM 层是"工作记忆"。

## 架构对比

| 方面 | Transformer（注意力） | 经典 SSM（S4） | **Mamba（选择性 SSM）** | 混合（如 Jamba） |
|---|---|---|---|---|
| 计算量 | `O(T²·d)` | `O(T·d·N)` | `O(T·d·N)` | 混合 |
| 解码内存 | `O(T)` KV 缓存 | `O(N)` 定长 | `O(N)` 定长 | 主要 `O(N)`，注意力层 `O(T)` |
| 动力学 | 依赖输入（softmax） | **固定** | **依赖输入（选择性）** | 混合 |
| 精确上下文召回 | 强 | 弱 | 弱 | 强（经注意力层） |
| 长上下文瓶颈 | 二次方 | 无 | 无 | 无（主要） |

## 为何重要 / 影响

- **选择性是概念上的突破。** S4 无法击败注意力的原因是其动力学与输入无关；Mamba 的 `Δ_t(x_t)` 恰好修复了这一点。这可以推广：任何固定动力学的序列模型都可能在数据相关的模型面前落败 —— 这一原则在现代架构设计中反复出现。
- **混合架构是其实际遗产。** 纯 Mamba 是一个研究成果；**MiniMax-01（3.5）、Nemotron-H（3.4）、GLM-4.5（3.6）** 是产品。它们部署了与注意力交错的 Mamba 风格 SSM 层，获得了 `O(T)` 效率的大部分好处，同时保留注意力的检索能力。当 2025 年的模型卡上说"线性注意力混合"或"SSM-Transformer 混合"时，指的就是这一家族。
- **线性注意力作为中间地带。** MiniMax-01 的"Lightning Attention"（3.5）是一种*线性化*注意力（经核化使 `T×T` 矩阵永不形成）而非 SSM，但目标一致：`O(T)` 计算量、定长状态。这两种方法（选择性 SSM、线性化注意力）正收敛到同一生态位。

## 复现 / 验证说明

- Mamba-3B 与 3B Transformer 的困惑度匹配在开源复现中可复现（官方 `mamba` 仓库和 `mamba2`）。
- "纯 SSM 在检索上表现不佳"这一发现在大海捞针和上下文学习基准上能干净地复现 —— 这如今已确立，也是大家都采用混合架构的经验性原因。
- 混合配方仍在成熟中；SSM 与注意力的确切比例以及注意力层放在何处都是活跃研究，尚未定论。请把具体的混合模型数值视作"实验室配方"而非"基本真理"。

## 图表

- [`mamba-ssm.svg`](../../assets/svg/mamba-ssm.svg) —— Transformer 注意力与 Mamba 选择性递推的对比，并附混合架构的结论。

## 本仓库中的相关内容

- Mamba 所挑战的注意力：[注意力（1.1）](../../01-foundations/01-attention-is-all-you-need/)、[FlashAttention（2.4）](../03-attention-efficiency/)。
- Mamba 落地生产之处：[MiniMax-01（3.5）](../../03-lab-architectures/05-minimax/)、[Nemotron-H（3.4）](../../03-lab-architectures/03-nvidia/)、[GLM-4.5（3.6）](../../03-lab-architectures/06-glm/)。
