# GPT 家族 — Radford (2018), Brown et al. (2020)

> **模块 1.3 ⭐** · 确立了**仅解码器 / 自回归 / 下一 token** 这一分支，*每一*现代 LLM 皆由此衍生。GPT-3 的"上下文学习（in-context learning）"是使规模比微调更重要的概念性突破。

**论文：**
- Radford, Narasimhan, Salimans, Sutskever — *Improving Language Understanding by Generative
  Pre-Training*，2018（GPT-1，从未上 arXiv，OpenAI 技术报告）。
  本地：[`papers/radford2018-gpt1-improving-language-understanding-by-generative-pretraining.pdf`](./papers/radford2018-gpt1-improving-language-understanding-by-generative-pretraining.pdf)
- Brown, Mann, Ryder, Subbiah, Kaplan, … — *Language Models are Few-Shot Learners*，NeurIPS 2020。
  ArXiv：[2005.14165](https://arxiv.org/abs/2005.14165)
  本地：[`papers/brown2020-gpt3-language-models-are-few-shot-learners.pdf`](./papers/brown2020-gpt3-language-models-are-few-shot-learners.pdf)

对比图示：[`pretraining-paradigms.svg`](../../assets/svg/pretraining-paradigms.svg)

---

## TL;DR

GPT-1 取了 Transformer 的**解码器**（BERT 丢弃的那一半），用朴素的**下一 token / 因果语言模型（causal LM）**目标在无标注文本上预训练，再为下游任务微调 —— 镜像 BERT，但在生成这一侧。GPT-3（175B）随后表明，在足够规模下，*微调步骤消失了*：你只需在提示中用几个例子描述任务（"少样本上下文学习（few-shot in-context learning）"），模型就能完成。这把 LLM 从"你需适应的预训练主干"重新定义为"你提示的通用引擎" —— 第三阶段每个实验室都为这一框架而构建。

## 此前的问题

- BERT（1.2）已经搞定*理解*这一侧，但其 MLM 目标使它成为一个糟糕的*生成器*。
- 生成式预训练已存在（ULMFiT），但基于 LSTM。
- 问题：一个用"预测下一 token"这一极其简单的目标训练的**仅解码器 Transformer** 能否成为有竞争力的通用模型？（GPT-1：能，在许多任务上与 BERT 持平。）以及：这种方式是否以 MLM 所不具备的方式*扩展*？（GPT-3：极其壮观地扩展。）

## 它达成了什么

### GPT-1 (2018)
- 仅解码器 Transformer，12 层，d=768，117M 参数。
- 在 BooksCorpus（约 7000 本独特书籍）上用 CLM 预训练，然后用任务特定的头（分类、蕴含、相似度、多选）逐任务微调。
- 尽管只用了约 1/4 的预训练数据，仍在所研究的 12 个任务中的 9 个上击败了 BERT —— 强有力的证据表明解码器形态 + 生成目标是可行的。

### GPT-3 (2020)
- 175B 参数（96 层，d=12288，88 头），在约 300B token 的经过过滤的 CommonCrawl + webtext + 书籍上训练。
- 头条结果：**少样本 / 单样本 / 零样本上下文学习**。无需任何参数更新，仅在上下文中放 `k` 个示例，GPT-3 就能完成翻译、问答、算术、代码补全、句中生词等，常常匹敌微调过的 BERT-large 模型。
- 展示了**能力随模型规模平滑扩展**（在多数任务上）—— 整个缩放定律项目（4.1）的经验锚点。

## 工作原理

### 目标 —— 简单得具有迷惑性

$$\mathcal{L} = -\sum_t \log p(x_t \mid x_{<t}; \theta)$$

就是这样。没有掩码技巧，没有区间破坏，没有辅助头。同一个损失在预训练和推理时都使用，因此**没有训练/推理不匹配**（BERT 的 MLM 有一个）。除了原始 Transformer 之外的唯一架构选择是：丢弃编码器和交叉注意力，保留带掩码自注意力的解码器。

### 为何这个目标能扩展

1. **无限数据**：任何文本都自动是一个带标注的示例（每个 token 都是前文的一个标签）。你永远不会用完。
2. **目标 = 部署**：一个被训练来预测下一 token 的模型，按构造，就是一个能*续写*任何提示的模型 —— 这正是用户想要的。BERT 无法被提示。
3. **压缩 = 理解**：一个能很好地预测下一 token 的模型，内部必须建模语法、语义、世界知识、推理 —— 任何有助于预测的东西。这是"预测下一 token → 通用智能"背后那个（如今已被验证的）押注。
4. **规模下的涌现行为**：在 117M 时"微调分类还不错"的同一架构，在 175B 时*少样本翻译*并*写代码*。这种行为不是被工程出来的；它从规模中涌现。（Wei 等人 2022 后来将其形式化为"涌现能力（emergent abilities）"。）

### 上下文学习（GPT-3 的关键概念贡献）

给定如下形式的提示：

```
Translate English to French:
cheese → fromage
sea → mer
rocket →
```

GPT-3 补全 `fusée` 而无需任何梯度步。模型在做**经注意力的元学习**：上下文中的示例配置了模型的行为。三种 regime：

| Regime | 提示包含 | 更新？ |
|---|---|---|
| 零样本（Zero-shot） | 仅任务描述 | 无 |
| 单样本（One-shot） | 1 个示例 | 无 |
| 少样本（Few-shot） | k 个示例（k ~ 10–100） | 无 |

正是这一点使"提示工程（prompt engineering）"成为一门学科，也使单个部署的模型能服务上千种任务。这也是对齐（4.3）变得必要的原因 —— 模型会字面意义地补全*任何*提示，包括有害的。

## 架构差异

### GPT-1 对比 Transformer (1.1)

| 方面 | Transformer (2017) | **GPT-1 (2018)** |
|---|---|---|
| 形态 | 编码器 + 解码器 + 交叉注意力 | **仅解码器**（编码器与交叉注意力被删除） |
| 目标 | seq2seq 翻译 | **下一 token CLM** |
| 位置编码（PE） | 正弦 | **学习式绝对** |
| 归一化 | post-LN | **post-LN**（GPT-2 会改为 pre-LN） |
| 微调 | 不适用 | 顶部加任务特定的头 |

### GPT-3 对比 GPT-1（规模改变了什么）

没有任何架构上的改变。GPT-3 就是"GPT-1，但参数 1500×、数据 400×，加上交替的稠密/稀疏注意力（用于长上下文）和一个学习式最终 LayerNorm。" GPT-3 的意义恰恰在于*架构没变* —— 只有规模变了，而能力涌现了。这是对缩放定律论题（4.1）最强有力的证据。

## 为何重要 / 遗产

- **仅解码器 + CLM 配方是默认选择。** 第三阶段的每个模型（Llama、Qwen、DeepSeek、GLM、Gemini 稠密版、MiniMax 的 softmax 注意力层，……）都使用*恰好*这一形态和目标。它们唯一改变的是块内放入哪些第二阶段组件。
- **上下文学习重新定义了产品。** 逐任务微调是 2018–2020 的世界；提示单个通用模型是 2021+ 的世界。这就是为什么对齐（4.3）—— 让模型*在任意提示下*表现良好 —— 成为一个首要研究领域。
- **规模押注。** GPT-3 是激发 Kaplan（4.1）和 Chinchilla（3.2 / 4.1）的存在性证明。没有 GPT-3，没人会相信"把它训得更大就行"。

## GPT *未*解决的问题

- **对齐**：基座 GPT-3 乐意地用任何内容补全"The top 10 ways to ___"。这一空白正是 InstructGPT/RLHF（4.3）所要弥合的。
- **推理**：GPT-3 的少样本算术时好时坏。弥合这一空白正是思维链（4.4）和 DeepSeek-R1（3.1 / 4.4）所要解决的。
- **长上下文**：GPT-3 的 2k 上下文按 2025 年的标准很小。扩展它正是 RoPE/YaRN 的故事（2.3）。

## 复现说明

- GPT-1 可从论文复现（且存在许多开源重新实现）。
- GPT-3 **从未开源**；其能力是被报告的，而非在规模上经独立验证。请把其头条数字视作*作者的声称*，与例如 Chinchilla/Llama 配方完全公开形成对比。
- "涌现能力"的框架此后受到争议（在某些更好的指标下，一些能力是平滑的）；但*实用*要点 —— 更大的模型会做定性上全新的事 —— 仍然成立。

## 图示

- [`pretraining-paradigms.svg`](../../assets/svg/pretraining-paradigms.svg) —— GPT 的 CLM 对比 BERT 的 MLM 对比 T5 的区间破坏。

## 本仓库中的相关内容

- GPT-1 所修改的底座：[Attention Is All You Need (1.1)](../01-attention-is-all-you-need/)。
- 微调最终为何被 RLHF 取代：[对齐 (4.3)](../../04-training-and-alignment/03-alignment/)。
- GPT-3 所激发的缩放故事：[缩放定律 (4.1)](../../04-training-and-alignment/01-scaling-laws/)。
