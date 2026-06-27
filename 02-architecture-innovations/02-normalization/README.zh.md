# 归一化 — LayerNorm, Pre-LN, RMSNorm, DeepNorm

> **模块 2.1 ⭐** · 四篇论文，一个问题：*归一化器放在哪里，它使用什么统计量？* 答案决定了你的模型能否在深度上训练。

**论文（全部本地位于 `./papers/`）：**
- Ba, Kiros, Hinton — *Layer Normalization*, 2016. ArXiv [1607.06450](https://arxiv.org/abs/1607.06450)
- Zhang & Sennrich — *Root Mean Square Layer Normalization*, NeurIPS 2019. ArXiv [1910.07467](https://arxiv.org/abs/1910.07467)
- Xiong et al. — *On Layer Normalization in the Transformer Architecture*, ICML 2020. ArXiv [2002.04745](https://arxiv.org/abs/2002.04745)
- Wang et al. — *DeepNet: Scaling Transformers to 1,000 Layers*, ICLR 2022. ArXiv [2203.00555](https://arxiv.org/abs/2203.00555)

![示意图](../../assets/svg/normalization.svg)

---

## 摘要（TL;DR）

原始 Transformer 在残差相加**之后**进行归一化（post-LN，后归一化）。这在 6–12 层时训练良好，但超过约 30 层就会发散，因为沿残差路径回流的梯度会被 LayerNorm 的方差项调制。**Pre-LN**（前置归一化，将归一化移到子层*之前*）恢复了一条干净的恒等残差路径，并在任意深度下稳定——这是每个现代 LLM 所采用的。**RMSNorm** 随后从 LayerNorm 中去掉均值减法（只保留 RMS 缩放），速度约快 7–9% 且无可测的质量损失——同样被普遍采用。**DeepNorm** 是一个巧妙的后归一化变体，通过在残差上引入单一标量 `α` 并配以匹配的初始化方案，使后归一化在 1000+ 层下稳定；它较为专用，在旗舰模型中罕见。

## 此前的问题

批归一化（Batch Normalization，Ioffe & Szegedy 2015）曾革命性地改变了 CNN，但对序列模型并不合适：当序列长度可变且注意力会混合位置时，"batch"统计量没有意义。**层归一化**（Layer Normalization，Ba 2016）就是其适配版本——在每个 token 的*特征*维度上独立归一化，不依赖 batch。原始 Transformer 在 **post-LN** 位置采用它（`LayerNorm(x + Sublayer(x))`），这是直到约 2019 年的默认做法。

后来人们尝试把 Transformer 堆叠得更深（以获取容量），训练却发散了。Xiong 等（2020）将原因归咎于 post-LN 的放置位置。

## 它达成了什么（逐篇论文）

### LayerNorm（Ba 2016）
- 定义了下面所有方法都在修改的那个运算。通过不依赖 batch 且按 token，使归一化在 RNN 和 Transformer 中变得实用。

### Pre-LN（Xiong 等 2020）
- 从理论与经验上证明了 **pre-LN**（`x + Sublayer(LN(x))`）具有更干净的梯度流：残差路径是纯恒等映射，因此流向早期层的梯度不会被 LN 的方差衰减。表明 pre-LN 能在*无需*学习率预热（warmup）的情况下、在更大深度上训练。
- 这一单独的架构改变，可以说是现代深度 LLM（32–120 层）最重要的"隐形"推动者。

### RMSNorm（Zhang & Sennrich 2019）
- 观察到 LayerNorm 中的**均值减法**在经验上并非必要——真正起作用的是重新缩放。RMSNorm 只保留 RMS（均方根，root mean square）分母。
- 比 LayerNorm 快约 7–9%，下游效果相同或略好。被 Llama、Qwen、DeepSeek、GLM 等采用——即基本上**每个 2022 年后的 LLM**。

### DeepNorm（Wang 等 2022）
- 对于*极端*深度（他们训练了 1000 层的 Transformer），pre-LN 的"最终表示偏弱"问题很重要：因为每个子层看到的是归一化（单位方差）的输入，残差流的幅度不会随深度增长，从而限制了表达能力。
- DeepNorm 保留**post-LN**，但将残差乘以一个常数 `α > 1`，并按 `β` 缩小子层初始化，使得初始化时 `α·x + Sub(x) ≈ x`——残差占主导，稳定性得以保持，同时保留了 post-LN 更强的梯度信号。稳定地训练了 1000 层模型，创下深度纪录。

## 工作原理 — 数学

### LayerNorm

$$\text{LN}(x) = \gamma \odot \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} + b, \quad
  \mu = \frac{1}{d}\sum_i x_i,\ \ \sigma^2 = \frac{1}{d}\sum_i (x_i - \mu)^2$$

`μ, σ²` 是**按 token**在特征维度 `d` 上计算的。`γ, b` 是按特征学习的。

### RMSNorm

$$\text{RMSNorm}(x) = \gamma \odot \frac{x}{\sqrt{\frac{1}{d}\sum_i x_i^2 + \epsilon}}$$

没有均值，没有偏置。其理由（Zhang & Sennrich §3）：在 LayerNorm 中，按 `1/√σ²` 的重新缩放才是防止幅度爆炸的部分；均值中心化是借用 BatchNorm 公式带来的副作用，贡献甚微。经验上：消融均值，毫无损失，省下一次求和与一次减法。

### Pre-LN 对比 post-LN — 为何放置位置重要

将一个子层封装写成：

```
post-LN:  y = LN(x + Sub(x))
pre-LN:   y = x + Sub(LN(x))
```

在 **post-LN** 中，对残差反向传播得到 `∂y/∂x = LN'(·)·(I + Sub'(x))`——`LN'` 因子依赖数据且可能很小，因此流向早期层的梯度被每个下游 LN 调制。在 **pre-LN** 中，残差项为 `∂y/∂x = I + Sub'(LN(x))·LN'(x)`，因此恒等映射 `I` 直接无损地流过。在深度下，这就是"能训练"与"发散"之间的差别。

pre-LN 的代价：因为每个子层的输入都被归一化为单位方差，残差流的幅度不会随深度增长，这可能限制表达能力。这正是 DeepNorm 在极端深度场景下所修复的问题。

### DeepNorm

$$y = \text{LN}\big(\alpha \cdot x + \text{Sub}(x)\big), \quad W_{\text{Sub}} \sim \mathcal{N}(0, \beta^2)$$

选取 `(α, β)` 使得初始化时 `α·x + Sub(x) ≈ x`——残差占主导，且 post-LN 的梯度表现良好。具体而言，注意力路径的 `α` 约为 `O(depth)` 量级，FFN 则不同。初始化缩放 `β` 使 `Sub(x)` 初始时保持较小。结果：post-LN 的训练信号 + 类 pre-LN 的稳定性。

## 架构差异（整个模块浓缩为一张表）

| 变体 | 位置 | 使用的统计量 | 稳定深度 | 2025 年 LLM 是否使用？ |
|---|---|---|---|---|
| Post-LN（原始） | 相加之后 | μ, σ² | ~12 | 仅遗留模型 |
| **Pre-LN** | 子层之前 | μ, σ² | 100+ | **是（配合下方的 RMSNorm）** |
| **RMSNorm** | （通常为 pre-LN） | 仅 σ²（无 μ） | 100+ | **是 — 通用** |
| DeepNorm | 相加之后 | μ, σ² + α,β 初始化 | 1000+ | 罕见；极端深度实验 |

## 为何重要 / 遗产

- **Pre-LN + RMSNorm 是隐形的默认选择。** 第三阶段的每个模型都在使用它。当模型卡上说"我们使用 RMSNorm"而无进一步说明时，意思就是 pre-LN + RMSNorm。
- 更深层的教训——**"保持残差路径干净"**——在现代 LLM 设计中反复出现。这正是激发残差流心智模型（1.0）的同一原则，也是 MTP 头（3.1）和 MoE 路由器（2.5）被设计为向残差"累加"而非"替换"的同一原因。
- DeepNorm 的 `(α, β)` 技巧是一个更宏大的 2022–2024 主题的先驱思想：**通过修正初始化与残差缩放**来稳定极端配置（例如 DeepSeek-V3 的无辅助损失 MoE 均衡，3.1，有同样的味道——让新机制在初始化时是微扰性的）。

## 复现说明

- RMSNorm"相对 LayerNorm 无质量损失"在 Llama 规模的消融中可复现。
- Pre-LN"无需预热即稳定"可复现；实践中，大多数现代训练出于其他原因（优化器状态、MoE 路由稳定性）*仍然*使用预热，因此"无需预热"更多是一个理论主张而非生产实践。
- DeepNorm 的 1000 层结果可复现，但配方较为挑剔；很少有团队有理由做到那么深，因为宽度 + MoE（2.5）通常比极端深度更具计算效率。

## 图示

- [`normalization.svg`](../../assets/svg/normalization.svg) — 四种布局并排展示，附带方程条以及"现代模型使用什么"的结论。

## 本仓库中的相关内容

- 归一化在 block 中的位置：[Transformer anatomy (1.0)](../../01-foundations/02-transformer-anatomy/)。
- 另一个"即插即用"的默认组件：[SwiGLU activations (2.2)](../04-activation-functions/)。
