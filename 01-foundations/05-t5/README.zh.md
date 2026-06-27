# T5 — Raffel et al. (2019)

> **模块 1.4** · **编码器–解码器 / 文本到文本（text-to-text）** 这一框架。值得阅读，因为 它是"一个模型、一个目标、所有任务"最干净的表述，且 一些 MoE 与 Google 内部设计仍使用编码器-解码器形态。

**论文：** Raffel, Shazeer, Roberts, Lee, Narang, Matena, Zhou, Li, Liu — *Exploring the Limits of
Transfer Learning with a Unified Text-to-Text Transformer*，JMLR 2020。
**ArXiv：** [1910.10683](https://arxiv.org/abs/1910.10683)
**本地：** [`papers/raffel2019-t5-exploring-the-limits-of-transfer-learning.pdf`](./papers/raffel2019-t5-exploring-the-limits-of-transfer-learning.pdf)

对比图示：[`pretraining-paradigms.svg`](../../assets/svg/pretraining-paradigms.svg)

---

## TL;DR

T5 把**每一**个 NLP 任务 —— 翻译、摘要、分类、问答、回归 —— 都重新表述为"文本进、文本出"，在输入前加一个任务标签（如 `translate English to German:`）。模型是标准的 Transformer 编码器–解码器（取自 1.1），用**区间破坏（span corruption）**预训练（掩码连续区间，把它们作为目标序列生成）。它在多数基准上匹配或击败了 BERT/GPT/BART，并且是迄今发表过的最详尽的预训练设计选择经验研究 —— 论文第 3 节就是一本手册。

## 此前的问题

到 2019 年，已有三种预训练配方（BERT 的 MLM、GPT 的 CLM、BART 的去噪），三种形态（仅编码器、仅解码器、编码器-解码器），却没有一个清晰的故事说明何时用哪个。每个任务还有自己的输出头和损失。T5 的贡献与其说是建模，不如说是**概念统一**：声明*每个*任务都是字符串→字符串，于是 一个模型 + 一个损失就能处理全部。

## 它达成了什么

- 一个模型、一个损失、一个推理流程，在 GLUE、SuperGLUE、CNN/DM 摘要、SQuAD、WMT 英→德/法/英上*同时*达到 SOTA。
- 一项**大规模消融研究**（论文主体），扫描了目标、架构、分词策略、数据集和规模。这是多年来"我该用什么预训练"的参考手册。
- **T5-11B** 是那个时代最大的编码器-解码器模型，是直到 GPT-3 之前一切的对比基线。

## 工作原理

### 区间破坏目标

类似 BERT 的 MLM，但不是预测单个被掩码的 token，而是掩码**连续区间**并把它们作为*序列*输出（这样解码器学的是生成，而不仅是分类）：

```
输入  (编码器):  Thank you 〈X〉 me to your party 〈Y〉 week
目标 (解码器):  〈X〉 inviting 〈Y〉 last
```

15% 的 token 被破坏；被破坏的 token 聚集成均长 3 的区间；每个区间被替换为一个哨兵 token `〈X〉, 〈Y〉, …`。解码器产出与原始 token 交错的哨兵。

为什么用区间而非单个 token？生成长度可变的输出更接近下游生成任务，且把目标紧凑打包使解码器更高效。为什么用哨兵？它们给解码器一个清晰的"每个区间去哪"的信号。

### 文本到文本的任务框架

每个任务都是字符串→字符串问题，由一个文本前缀消歧：

| 任务 | 输入 | 输出 |
|---|---|---|
| 翻译 | `translate English to German: That is good.` | `Das ist gut.` |
| 摘要 | `summarize: [article text]` | `[summary]` |
| 分类 | `cola sentence: The coin is easy to bite.` | `acceptable` |
| 回归 | `stsb sentence1: … sentence2: …` | `3.8`（作为文本） |
| 问答 | `question: … context: …` | `[answer span]` |

这与 **GPT-3 后来用于上下文学习的同一想法** —— 任务规约是文本的，而非架构的。T5 需要前缀；GPT-3 需要前缀*和*示例。概念谱系是直接的。

## 相对 Transformer (1.1) 的架构差异

| 方面 | Transformer (2017) | **T5 (2019)** |
|---|---|---|
| 目标 | seq2seq 翻译 | **区间破坏**（一种去噪目标） |
| 任务处理 | 每个任务一个模型 | **文本前缀 + 所有任务字符串 I/O** |
| 位置编码（PE） | 正弦 | **相对位置偏置**（分桶）—— RoPE 思想的先驱 |
| 分词 | 临时 wordpiece | **SentencePiece**，32k unigram BPE |
| 规模 | 65M / 213M | 最高 **11B** |

T5 的**相对位置偏置**（加到注意力分数上，按相对距离的桶学习）值得注意：它是编码器-解码器世界对"正弦位置编码太死板"的回答，在概念上邻近 ALiBi（2.3）和 RoPE（2.3）—— 三者都编码*相对*位置而非绝对位置。

## 为何重要 / 遗产

- **文本到文本 / "指令前缀"理念**直接预示了指令微调（4.3），是每个现代聊天模型的系统提示 + 用户消息格式在精神上的祖先。
- **消融手册**（目标选择、区间长度、词表大小、数据集）成了预训练设计的参考。它的许多结论（"15% 掩码、均长 3 的区间破坏是个好默认"）被沿用了多年。
- **编码器-解码器形态**在某些地方存活：GLM-4.5（3.6）和某些 Google 模型保留编码器-解码器或部分变体；翻译系统仍在使用它。但对于通用 LLM，仅解码器形态（1.3）因简洁和规模效率而胜出。

## T5 *未*成为什么

旗舰 LLM 的形态。到约 2022 年已清楚，仅解码器 + CLM（1.3）更简单，没有训练/推理目标不匹配（CLM 是生成的；区间破坏的哨兵-目标格式略显人为），且因没有重复的编码器/解码器参数而每参数扩展更好。T5 的*理念*（文本到文本、相对位置、区间去噪）延续了下来；它的*形态*大多没有。

## 复现说明

完整的 T5 配方是开放的（`t5x`、`transformers`）。所有基准数字可复现。消融是其中有价值的部分 —— 把论文 §3 当作一份独立的设计指南来读。

## 图示

- [`pretraining-paradigms.svg`](../../assets/svg/pretraining-paradigms.svg) —— T5 的区间破坏对比 BERT 的 MLM 对比 GPT 的 CLM。

## 本仓库中的相关内容

- T5 所保留的形态：[Attention Is All You Need (1.1)](../01-attention-is-all-you-need/)。
- 取代 T5 的形态：[GPT 家族 (1.3)](../04-gpt-family/)。
- T5 的相对位置偏置 → [位置编码 (2.3)](../../02-architecture-innovations/01-positional-encoding/)。
