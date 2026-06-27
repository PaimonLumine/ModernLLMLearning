# NVIDIA — Nemotron-4, Nemotron-H, Llama-Nemotron, NV-Embed

> **模块 3.4** · NVIDIA 的独特贡献在于*面向对齐的系统级数据精选（data curation）*
> （Nemotron-4 340B 的合成数据流水线）、大规模的 **Mamba-Transformer 混合**
> （Nemotron-H）、**高效推理蒸馏**（Llama-Nemotron），以及一个强大的
> **纯编码器嵌入模型**（NV-Embed —— BERT 分支的现代延续，1.2）。

**论文（本地存放于 `./papers/`）：**
- NVIDIA — *Nemotron-4 340B Technical Report*, 2024. ArXiv
  [2406.11704](https://arxiv.org/abs/2406.11704)
- NVIDIA — *Nemotron-H: A Family of Accurate and Efficient Hybrid Mamba-Transformer Models*,
  2025. ArXiv [2504.03624](https://arxiv.org/abs/2504.03624)
- Bercovich et al. — *Llama-Nemotron: Efficient Reasoning Models*, 2025. ArXiv
  [2505.00949](https://arxiv.org/abs/2505.00949)
- Lee, Chen, et al. — *NV-Embed: Improved Techniques for Training LLMs as Generalist Embedding
  Models*, 2024. ArXiv [2405.17428](https://arxiv.org/abs/2405.17428)

---

## TL;DR

NVIDIA 的 LLM 工作横跨四个方向，每个在架构上都各具特色：

1. **Nemotron-4 340B** —— 一个 340B 稠密模型，其主要贡献是**合成数据对齐流水线**：NVIDIA 训练了一组小模型（Nemotron-4-340B-Instruct、-Reward、-Base）来*生成*用于对齐旗舰模型的 SFT/偏好数据。这是"无需人类参与的对齐"这一命题的系统化实现。
2. **Nemotron-H**（2025）—— 架构上最有趣的一个：一个**混合 Mamba-Transformer**（以 Mamba/SSM（状态空间模型）层为主，每 4–6 层穿插一次注意力）加上**深度向上扩展（DUS）**（取一个预训练模型，插入新层，继续预训练以低成本增加深度）。这是 NVIDIA 在混合架构浪潮中的入场作（参见 MiniMax-01 3.5、GLM-4.5 3.6）。
3. **Llama-Nemotron** —— 取 Llama-3 模型并从教师模型（R1 风格）**蒸馏推理** + RL，聚焦于*高效*推理（模型逐提示决定是输出一段长的 `think` 轨迹还是直接作答）。其架构杠杆是一个"推理模式"开关，而非新的模块。
4. **NV-Embed** —— 一个**纯编码器**模型（BERT 分支，1.2），通过对比学习 + 指令技术为文本嵌入/检索做微调。这是 LLM 们本已放弃的双向编码器形态的现代、具竞争力的延续。

## 此前的问题 / 各自的成就

### Nemotron-4 340B (2024)
- 340B 稠密解码器，在 8T tokens 上训练。
- 头条是**通过合成数据实现对齐**：NVIDIA 构建了 Nemotron-4-340B-Reward（奖励模型）、-Instruct（SFT（监督微调）教师），并用它们（加上一个较早的模型 HelpSteer）来*生成* SFT 与偏好数据，而非采集人类标注。随后 340B-Instruct 模型在这套合成数据上完成对齐。这是 RLAIF/Constitutional AI（4.3）的大规模系统化。
- 证明了完全开放（权重 + 合成数据生成模型*同样*开放）的对齐流水线也能产出有竞争力的聊天模型 —— 对缺乏人工标注基础设施的团队很有价值。

### Nemotron-H (2025) —— 混合架构
- 一个由 **Mamba-Transformer 混合**构成的家族（8B、56B、253B），其中最大者为混合专家（MoE）模型：约 75–85% 的层是 Mamba 风格的 SSM（2.6），每 4–6 层 SSM 间插一层注意力（比例与位置均经过调优）。目标正是标准的混合架构卖点：用 SSM 的 `O(T)` 计算与 `O(1)` 解码内存承担模型的主体部分，用注意力处理精确的上下文内召回。
- **深度向上扩展（DUS）**：取一个预训练的较小模型（如 Nemotron-H-8B），在既有层之间插入新的（已初始化的）层使深度大致翻倍，再继续预训练。这让大多数层能复用预训练权重作为热启动，从而*低成本*地增加深度。与宽度增长结合，即可用远低于从头训练的成本得到一个更大的模型。
- 报告称以更低的推理延迟达到与稠密 Transformer 相当的质量（SSM 层比注意力更快，长上下文下尤其如此）。

### Llama-Nemotron (2025)
- 以 Llama-3.1-8B/70B/405B 为底座，施加**推理蒸馏**（在 R1/o1 风格推理轨迹上做 SFT）+ RL（强化学习），关键转折是一个**动态推理开关**。模型被训练为在两种模式下工作 —— "reasoning"（输出长轨迹）与"chat"（直接作答）—— 可通过系统提示切换。由用户/模型逐提示决定推理是否值得这点延迟。
- 架构上是极简的（就是 Llama-3）；贡献在于*为高效推理而做的训练*以及逐提示的模式切换。

### NV-Embed (2024)
- 一个**解码器模型改作编码器**用于嵌入，做法包括：(a) 去掉最后一层的因果掩码（双向），(b) 在带指令前缀的文本对数据上做对比微调，(c) 隐注意力池化（latent-attention pooling，取代均值/末位 token）将序列聚合为单一嵌入。
- 发布时登顶 MTEB 检索排行榜。在架构上它提醒我们编码器形态（1.2）依然活跃 —— 而且你可以通过解开最后一层掩码 + 微调，从纯解码器检查点*恢复*双向性，而不必另训一个 BERT。

## 各架构组件如何工作

### Nemotron-H 的混合布局

一个 Nemotron-H 的模块堆叠大致如下（示意）：

```
[SSM] [SSM] [SSM] [SSM] [Attn] [SSM] [SSM] [SSM] [SSM] [Attn] …
```

即 4 层 SSM 后接 1 层注意力，如此重复。注意力层提供精确召回通路（2.6）；SSM 层提供廉价的长程混合。具体比例（4:1、5:1 等）以及注意力层放在何处是一个活跃的设计选择 —— Nemotron-H 的贡献在于证明这在 8B–253B 规模上有效，并在质量/延迟的帕累托前沿上同时击败纯 Mamba（在检索上吃亏）与纯 Transformer（长上下文下更慢）。

这与 MiniMax-01（3.5，用线性注意力替代 SSM 但保持同样的"混合 softmax 注意力"结构）和 GLM-4.5（3.6）是相同的设计哲学。2024–2025 的混合浪潮收敛于"以线性为主 + 周期性 softmax 注意力"。

### 深度向上扩展（DUS）

```
原始 8B（32 层）:  L1 L2 L3 ... L32
DUS 后（56B, ~64 层）:  L1 L1' L2 L2' L3 L3' ... L32 L32'
其中 L_i' 是新插入在既有层之间的、随机初始化的层。
继续预训练 → 新层学习，旧层适应。
```

这是一种"增深度、复用权重"的策略 —— 比从头训练更大的模型更便宜（一半的层保留了预训练特征），且在推理密集型任务上比朴素的宽度扩展更有效（深度有助于推理）。它邻近"深度方向缩放"的思想以及 Net2Net 风格的权重初始化。

### NV-Embed 的解码器作编码器

将纯解码器 LLM 变成强嵌入模型的几个技巧：
1. 在最后 `k` 层（通常就是最后 1 层）**移除因果掩码** → 表征获得双向上下文。
2. **隐注意力池化**：学习一小批"查询" token 去对序列做注意力以产出最终嵌入，而非做均值池化或取末位 token。这比均值池化更具表达力，且规避了"因果模型中末位 token 只能看到左侧上下文"的问题。
3. **指令前缀对比训练**：用任务特定的前缀（"Represent this sentence for retrieving relevant documents:"）训练，使一个模型服务于多种嵌入任务。

## 架构对比

| 模型 | 形态 | 注意力 | SSM/线性 | FFN | 备注 |
|---|---|---|---|---|---|
| Nemotron-4 340B | 解码器 | GQA | — | 稠密 SwiGLU | 合成数据对齐流水线 |
| Nemotron-H | 解码器混合 | 稀疏（每 4–6 层） | **Mamba SSM（多数层）** | SwiGLU | **混合 + DUS** |
| Llama-Nemotron | Llama-3（解码器） | GQA | — | SwiGLU | 推理模式开关（训练层面，非架构） |
| NV-Embed | 解码器 → 编码器 | 末层去掩码 | — | SwiGLU | 隐注意力池化，对比 |

## 为何重要 / 影响

- **Nemotron-4 的合成数据对齐**是一个证据点：开放生态在*没有*专有的人工标注偏好数据的情况下，也能产出前沿对齐模型 —— 这是实质性的民主化。
- **Nemotron-H 是 NVIDIA 的混合架构押注**，它与 MiniMax-01、GLM-4.5 一同出现，证实混合架构是 2025 年的设计趋势而非孤例。具体的 SSM:注意力比例以及 DUS 深度增长技巧都是可复用的。
- **NV-Embed 让编码器分支保持活跃**，并表明嵌入不需要另训一个 BERT 模型 —— 解码器 LLM + 末层去掩码 + 隐池化 + 对比微调就是现代配方。
- **Llama-Nemotron 的高效推理开关**预示了 2025 年的一个主题：并非每个提示都需要 1000-token 的推理轨迹；让模型自行选择是真实的效率收益。

## 复现 / 验证说明

- Nemotron-4 340B、Nemotron-H（8B 变体）、Llama-Nemotron 与 NV-Embed 均为**开放权重** —— 能力可直接验证。合成数据*流水线*（Nemotron-4-340B-Reward 等）同样开放，这很罕见也很有价值。
- Nemotron-H"以更低延迟击败纯 Transformer"的说法依赖于基准；请在自己的工作负载上验证，尤其是检索密集型任务 —— 混合架构的稀疏注意力可能反而受损。
- DUS 的有效性有报告，但其配方（在哪里插入层、继续预训练多久）很讲究 —— 应视作"实验室配方"而非定论。

## 本仓库中的相关内容

- 混合架构家族：[Mamba（2.6）](../../02-architecture-innovations/06-alternative-architectures/)、[MiniMax-01（3.5）](../05-minimax/)、[GLM-4.5（3.6）](../06-glm/)。
- NV-Embed 所延续的编码器分支：[BERT（1.2）](../../01-foundations/03-bert/)。
- Llama-Nemotron 所加入的推理谱系：[DeepSeek-R1（3.1）](../02-deepseek/)、[推理（4.4）](../../04-training-and-alignment/04-reasoning/)。
- 合成数据对齐背景：[对齐（4.3）](../../04-training-and-alignment/03-alignment/)。
