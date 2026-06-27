# 激活函数 —— GLU Variants Improve Transformer（SwiGLU）

> **模块 2.2 ⭐** · Noam Shazeer 的一篇短论文，悄然成为前馈网络（FFN）的通用默认选择。自 PaLM（2022）以来的每一款旗舰 LLM 都使用 **SwiGLU**。

**论文：** Shazeer —— *GLU Variants Improve Transformer*（GLU 变体改进 Transformer），2020。
**ArXiv：** [2002.05202](https://arxiv.org/abs/2002.05202)
**本地：** [`papers/shazeer2020-glu-variants-improve-transformer.pdf`](./papers/shazeer2020-glu-variants-improve-transformer.pdf)

![diagram](../../assets/svg/activations.svg)

---

## TL;DR

经典的 Transformer FFN 是 `FFN(x) = max(0, x·W_up)·W_down` —— 一个固定的非线性（ReLU）夹在两次矩阵乘法（matmul）之间。Shazeer 的想法：用一个**可学习的、依赖数据的门（gate）**替换固定非线性 —— `FFN(x) = (act(x·W_up) ⊙ x·W_gate)·W_down`，其中 `⊙` 是逐元素乘积，`W_gate` 是第三个可学习矩阵。这就是**门控线性单元（GLU）**家族，而以 `silu`（又称 Swish）作为激活函数的变体 —— **SwiGLU** —— 是最终的胜者。在 FLOPs 匹配的情况下，它比 ReLU/GeLU FFN 改善了约 0.3–0.5% 的损失，对于一处一行级别的改动来说，这相当可观。

## 此前的问题

FFN 是 Transformer 中绝大多数参数所在之处（它是 `4·d_model` 宽度的多层感知机（MLP）），因此其设计影响巨大。到 2020 年，正在使用的激活函数有：

- **ReLU**（原始 Transformer，1.1）：`max(0, x)`。硬性置零 → 约 50% 的单元可能"死亡"（永不激活），浪费容量。
- **GeLU**（GPT-2、BERT-large）：`x·Φ(x)`，一种平滑的 ReLU。梯度更好，没有死亡单元，但仍是逐元素应用的*固定*函数。

问题在于：同样的 FLOPs 有没有更好的用法？

## 它取得了什么成果

Shazeer 做了一个干净的消融实验：同一个 Transformer，相同的 FLOPs，只有 FFN 的激活函数不同。GLU 家族（尤其是 SwiGLU 和 GeGLU）在所测试的每一种配置上都击败了 ReLU 和 GeLU 基线。以损失衡量改进虽小（约 0.3–0.5%），但在推理时是**免费的**（同一架构家族），并且**在任何地方都能复现** —— 这正是它成为通用选择的原因。

## 工作原理

### 门控线性单元（一般形式）

$$\text{GLU}(x) = (xW_1 \odot \sigma(xW_2)), \quad \sigma = \text{some activation}$$

输出是 `x` 的两个线性投影的**逐元素乘积**。一个投影是"值（value）"路径；另一个经过 `σ` 处理，是决定每个特征上该值是否通过的"门（gate）"。这个门是**依赖数据的**（它依赖于 `x`），不同于 ReLU/GeLU —— 后者的门是激活前值的固定函数。

### Shazeer 测试的变体

| 名称 | 公式 | 说明 |
|---|---|---|
| ReGLU | `(xW_1) ⊙ ReLU(xW_2)` | 采用 ReLU 门的 GLU |
| GeGLU | `(xW_1) ⊙ GeLU(xW_2)` | 采用 GeLU 门的 GLU |
| **SwiGLU** | `(xW_1) ⊙ Swish(xW_2)` = `(xW_1) ⊙ (silu(xW_2))` | **胜出者** |

其中 `silu(x) = x·σ(x)`（sigmoid 线性单元，又称 Swish）。

### FLOPs 对齐技巧（重要且容易出错）

一个朴素的 GLU FFN 有**三**次矩阵乘法（`W_up, W_gate, W_down`），而经典 FFN 只有**两**次，因此在相同 `d_ff` 下要多 50% 的 FLOPs。为使比较公平，Shazeer **将 `d_ff` 缩小为原来的 2/3**，使参数量和 FLOPs 与基线匹配。由此形成的标准约定是：

```
经典:     d_ff = 4 · d_model                          (2 次矩阵乘法)
SwiGLU:   d_ff = (2/3) · 4 · d_model  ≈  2.67 · d_model   (3 次矩阵乘法，~相同 FLOPs)
```

这就是为什么你会在每个 SwiGLU 模型配置中看到 `d_ff ≈ 2.67·d_model`（或取整后的值）—— 它是与经典 `4·d_model` 在 FLOPs 上等价的对应值。

### 门为何有效

像 ReLU 这样的固定激活对每个输入的每个特征都施加*相同*的阈值（零）。而可学习的门 `x·W_gate` 能为每个输入产生*不同*的门控模式 —— 对"代码"token 它可能调高语法特征，对"法语"token 调高语言特征，等等。这是一个微小的逐 token 路由决策，在概念上是混合专家（MoE，2.5）的一个微型表亲 —— 而这一经验性收益与"更依赖数据的路由 = 更好"相一致。

## 架构对比

| FFN 变体 | 矩阵乘法数 | d_ff（FLOPs 匹配） | 用于 |
|---|---|---|---|
| ReLU | 2 | 4·d | Transformer 2017、BERT、GPT-1/2 |
| GeLU | 2 | 4·d | GPT-2/3、BERT-large |
| **SwiGLU** | 3 | **(2/3)·4·d ≈ 2.67·d** | **Llama、Qwen、DeepSeek、GLM、MiniMax、PaLM、Gemma、Mistral** |

## 为何重要 / 影响

- **广泛采用。** 找出一款 2022 年以后*不*使用 SwiGLU 的旗舰 LLM —— 名单很短。其代价（多一次矩阵乘法）微不足道；收益（一致的损失改善）在各实验室都能复现。这是现代 LLM 架构中最干净的"免费午餐"。
- **"依赖数据的门控"思想可以推广。** SwiGLU 的门是一个逐 token、逐特征的路由决策。同样的理念 —— *让数据决定激活哪条路径* —— 在更大规模的 MoE 路由（2.5）和注意力规模的 DeepSeek MLA（3.1）中都有体现。一旦你把 SwiGLU 看作"尽可能小的可学习门"，2022–2024 年的其余架构文献读起来就更连贯了。
- **silu 普遍成为默认激活函数。** 即使在 FFN 之外（例如某些注意力门控、某些 SSM 模块如 Mamba 的选择性门，2.6），`silu` 如今也是首选的平滑非线性函数。

## 复现说明

该消融实验规模小且干净 —— 极易复现。约 0.3–0.5% 的损失改善虽不显著，但**极其一致**，这正是它成为通用选择的唯一原因：任何单个实验室都可能将其当作噪声而忽略，但每个尝试它的实验室都看到了同样的方向。

## 图表

- [`activations.svg`](../../assets/svg/activations.svg) —— ReLU、GeLU、SwiGLU 的 FFN 结构并排对比，并附 FLOPs 对齐说明。

## 本仓库中的相关内容

- 它所在的模块：[Transformer 解剖（1.0）](../../01-foundations/02-transformer-anatomy/)。
- "可学习门控"的更大规模版本：[混合专家（2.5）](../05-mixture-of-experts/)。
- Shazeer 的名字再次出现之处：[MQA（2.4）](../03-attention-efficiency/)、[稀疏 MoE（2.5）](../05-mixture-of-experts/) —— 他单枪匹马写出了三篇被引最多的"即插即用（swap-in）"论文。
