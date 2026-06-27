# Google — PaLM、Chinchilla、Gemini

> **模块 3.2 ⭐** · Google 的架构贡献与其说是"某个单一的新组件"，不如说是
> *告诉所有人该如何训练的缩放定律框架*（Chinchilla），加上
> *前馈网络（FFN）中的并行技巧*（PaLM），再加上*原生多模态与长上下文*（Gemini）。
> 尤其是 Chinchilla，是那个时代最具影响力的*训练*成果。

**论文（本地存放于 `./papers/`）：**
- Chowdhery, Narang, Devlin, … — *PaLM: Scaling Language Modeling with Pathways*（《PaLM：用 Pathways 扩展语言建模》），2022/2023。
  ArXiv [2204.02311](https://arxiv.org/abs/2204.02311)
- Hoffmann, Borgeaud, Mensch, … — *Training Compute-Optimal Large Language Models*（《训练计算最优的大语言模型》，Chinchilla），2022。ArXiv [2203.15556](https://arxiv.org/abs/2203.15556)
- Gemini Team, Google — *Gemini: A Family of Highly Capable Multimodal Models*（《Gemini：一系列能力极强的多模态模型》），2023。
  ArXiv [2312.11805](https://arxiv.org/abs/2312.11805)

**示意图：**[`chinchilla-scaling.svg`](../../assets/svg/chinchilla-scaling.svg)

---

## TL;DR

- **PaLM**（540B，2022）：用 **Pathways**（Google 的模型并行训练系统）扩展了纯解码器（decoder-only）Transformer，并加了一个小改动——**FFN 中的并行计算**（`FFN(x) = FFN(LN(x)) + x`，注意力与 FFN 并行而非串行）。主要是一个"我们能把它做大"的演示，但并行 FFN 的技巧在后来的一些设计中被保留下来。
- **Chinchilla**（70B，2022）：*真正的*贡献是**计算最优缩放定律**——表明在固定算力下，应当*同等*地扩展参数和数据（约每个参数 20 个 token）。GPT-3 严重欠训练；Chinchilla 70B 用更少的算力击败了 GPT-3 175B。这一结果重塑了每个实验室的训练预算。*（缩放定律在模块 4.1 中完整讲解；本模块聚焦于架构层面。）*
- **Gemini**（2023）：Google 的旗舰模型家族——**原生多模态**（文本、图像、音频、视频从一开始就联合训练，而非事后拼接）以及超长上下文。其架构并未完全公开，但其*设计哲学*（从零开始做多模态、通过高效注意力实现长上下文、各尺寸均有稠密（dense）+ 混合专家（MoE）变体）影响深远。

## 之前的问题 / 各自的成果

### PaLM（2022）
- 演示了通过 **Pathways** 在 6144 个张量处理单元（TPU）v4 芯片上训练一个 540B 的稠密模型——在当时是规模最大的高效训练运行之一。确立了纯解码器方案（1.3）能平滑扩展到 540B。
- 展示了**少样本/思维链能力**随规模涌现（540B 模型在多步推理上远好于 8B/62B 变体——这是"涌现"的早期证据，后来被 Schaeffer 等人 2023 年的工作所复杂化，但方向上属实）。
- 并行 FFN 的改动：`y = x + FFN(LN(x))` *与* `y = y + Attn(LN(x))` 合并，使 FFN 和注意力并行运行而非串行。省去一次残差+LN 的往返；对质量的影响微乎其微，效率略有提升。被部分模型采用（GPT-J、一些 PaLM 的后继者），但并不普遍。

### Chinchilla（2022）——训练定律论文
- **头条结果**：以正确的逐 `(N, D)` 学习率调度和修正后的 FLOP 估计，重做了 Kaplan 的缩放定律研究（4.1）。发现计算最优点的 `N` 和 `D` *同等*扩展——大约**每个参数 20 个 token**。Kaplan 早期给出的解读（"参数扩展得比数据更快"）受到不匹配学习率调度的偏置。
- **后果**：GPT-3（175B 参数，约 300B token，约 1.7 tok/param）*严重欠训练*。Chinchilla（70B 参数，1.4T token，约 20 tok/param）用*更少*的算力在大多数基准上击败了 GPT-3 175B。
- 重塑了每个实验室的训练预算：整个领域从"造出你能造的最大的模型"转向"在给定算力预算下，造出你能造的最大的*数据集*"。Llama-2（2023），尤其是 Llama-3（2024），遵循了 Chinchilla 的处方（并在此之上进一步过训练）。

### Gemini（2023）
- **原生多模态**：从一开始就在同一序列中交错训练文本+图像+音频+视频，用单一 Transformer 处理分词后的多模态输入。早期的"多模态"模型（LLaVA、Flamingo）把视觉编码器拼接在文本 LLM 之上；而 Gemini 是联合训练的。这是 2024 年以后多模态旗舰模型最常复制的设计选择。
- **长上下文**：Gemini 1.5 Pro 发布了**1M-token 上下文**（实验性支持 2M）——是首个在该规模上广泛可用的模型。其机制（据 Google 的 1.5 报告）是高效注意力、类环形注意力的分布式上下文以及重度基础设施的组合；其*架构*细节并未完全公开。
- 跨 Nano/Flash/Pro/Ultra 各尺寸的**稠密 + MoE 变体**——该家族表明，同一训练方案可通过 MoE/稠密的切换（2.5）从端侧扩展到旗舰。

## 各架构组件如何工作

### PaLM 的并行 FFN

标准块（1.0）：`x → LN → Attn → +x → LN → FFN → +x`。两个串行子层。
PaLM：`x → LN →（Attn、FFN 并行）→ +x`。一个融合子层。

```
classic:    h = x + Attn(LN(x));    h = h + FFN(LN(h))
PaLM:       h = x + Attn(LN(x)) + FFN(LN(x))     ← 单一共享 LN，并行分支
```

权衡：在同一层内，FFN 看不到注意力的输出（反之亦然），因此信息流略有不同。经验上对质量基本中性，速度略快。这并非承重性的创新——大多数后续模型仍保持串行——但它是一个有用的提醒："两个子层"的结构是一种约定，而非硬性要求。

### Chinchilla 的定律（简述；完整讲解见 4.1）

$$L(N, D) = E + \frac{A}{N^\alpha} + \frac{B}{D^\beta}, \quad \text{with } \alpha/\beta \approx 1$$

对于算力 `C = 6·N·D`，最优分配为 `N* ∝ C^{0.5}`、`D* ∝ C^{0.5}`——即同等扩展，约 20 tokens/param。完整推导以及 2024 年的"过训练"改进见[模块 4.1](../../04-training-and-alignment/01-scaling-laws/)。

### Gemini 的从零开始多模态

Google 公开的架构细节：所有模态都被分词为统一的序列（图像通过视觉分词器，音频通过类似的编码器），由单一 Transformer 处理交错的数据流。与拼接式多模态的关键对比：

- **拼接式**（LLaVA 风格）：冻结一个视觉编码器（CLIP/SigLIP），将其嵌入投影到 LLM 的空间，在图文对上微调 LLM。便宜，但 LLM 并不"原生地看见"图像——它看见的是投影。
- **原生式**（Gemini 风格）：从一开始就在交错的多模态序列上，*与* LLM 一起训练视觉分词器。模型从零学习跨模态注意力。

原生式更昂贵，但能提供更好的跨模态对齐；这是大多数 2024 年以后的前沿多模态模型所转向的方向。

## 架构对比（Google 的谱系）

| 模型 | 结构 | 注意力 | FFN | 多模态 | 上下文 |
|---|---|---|---|---|---|
| PaLM（2022） | 纯解码器 | MHA（后来在 PaLM-2 中为 MQA） | SwiGLU，并行 | 仅文本 | 2k |
| Chinchilla（2022） | 纯解码器 | MHA | 稠密 | 仅文本 | 标准 |
| Gemini 1.0（2023） | 纯解码器（部分变体为编码器-解码器） | 高效注意力（细节未公开） | 按尺寸稠密/MoE | **原生** | 长 |
| Gemini 1.5（2024） | 同上 | **环形注意力** + 高效 | 稠密/MoE | 原生 | **1M–2M** |

## 为何重要 / 遗产

- **Chinchilla 是那个时代被引用最多的训练成果。** 2022 年年中以后训练的每个模型都以约 20 tok/param 作为基线（许多现在远超于此进行过训练）。Kaplan→Chinchilla→过训练这一脉络是模块 4.1 的主线。
- **原生多模态**确立了模板：到 2024 年，"从零开始联合训练文本+视觉+音频"成为前沿多模态模型的默认做法（GPT-4o、Gemini、Qwen-VL、GLM-4V）。
- **Pathways + 长上下文基础设施**支撑了 1M+ 上下文时代；即使*架构*是标准的，使其可部署的是*系统*层面工作（环形注意力、分布式 KV 缓存、专家并行）。Google 在这里的贡献，系统层面的分量与架构层面相当。

## 复现 / 验证说明

- Chinchilla 的定律在公开的重新拟合中可复现；约 20 tok/param 的处方是稳健的。2024 年的"过训练"改进（把小模型训练到远超 Chinchilla 以换取更便宜的推理）也得到良好复现（Llama-3、Qwen2.5）。
- PaLM 和 Gemini **并非开放权重**，因此它们的能力是被报告的，而非在权重层面经过独立验证。Chinchilla 的*方案*是可复现的（并且确实被 Llama-2 等复现了）。
- Gemini 的架构细节部分未公开；请将具体内容（"环形注意力"、"Pro 中的 MoE"）视为 Google 自述。其*设计哲学*（原生多模态、长上下文）才是可验证的贡献。

## 图

- [`chinchilla-scaling.svg`](../../assets/svg/chinchilla-scaling.svg) —— Kaplan 对比 Chinchilla 对比 2024 年的过训练转向。

## 本仓库中的相关内容

- 完整的缩放定律：[缩放定律（4.1）](../../04-training-and-alignment/01-scaling-laws/)。
- MoE 维度的切换：[MoE（2.5）](../../02-architecture-innovations/05-mixture-of-experts/)。
- 凝练了后 Chinchilla 开放方案的 DeepSeek 模板：[DeepSeek（3.1）](../02-deepseek/)。
