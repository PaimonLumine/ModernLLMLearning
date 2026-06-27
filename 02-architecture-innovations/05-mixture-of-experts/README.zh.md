# 混合专家 —— 稀疏 MoE、GShard、Switch Transformer

> **模块 2.5 ⭐** · 一种让你在扩展*参数*（容量）的同时不必扩展*FLOPs*（每 token 计算量）的机制。2024 年以后的每一款旗舰 —— DeepSeek-V3、Qwen2.5-MoE、GLM-4.5、Llama-4、Mixtral —— 都是 MoE。

**论文（本地位于 `./papers/`）：**
- Shazeer, Mirhoseini, Dutkiewicz, Le, Davis, Chen, …… —— *Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer*（惊人的大神经网络：稀疏门控混合专家层），ICLR 2017。ArXiv [1701.06538](https://arxiv.org/abs/1701.06538)  *（稀疏 MoE，原始论文）*
- Lepikhin, Lee, Xu, Chen, Schuster, Qi, …… —— *GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding*（GShard：用条件计算与自动分片扩展巨型模型），2020。ArXiv [2006.16668](https://arxiv.org/abs/2006.16668)
- Fedus, Zoph, Shazeer —— *Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity*（Switch Transformer：用简单高效的稀疏性扩展到万亿参数模型），JMLR 2022。ArXiv [2101.03961](https://arxiv.org/abs/2101.03961)

![diagram](../../assets/svg/mixture-of-experts.svg)

---

## TL;DR

稠密 FFN 对每个 token 施加*相同*的矩阵乘法。**混合专家（MoE）**层用 `N` 个并行 FFN（"专家"）替换那个单一 FFN，并用一个**路由器（router）**把每个 token 只送到其中 top-`k` 个（通常 `k=1` 或 `2`）。模型现在拥有 `N×` 的参数，但每 token 只有约 `k/N×` 的 FLOPs —— 你在每单位算力上获得更多容量，代价是内存（所有专家都必须驻留）以及路由 + 负载均衡的工程开销。Switch Transformer（2021）证明这可以扩展到万亿参数；DeepSeekMoE（2024）加入了**共享专家（shared expert）**的理念（一个始终开启的专家处理通用知识，被路由的专家各自专精），这就是现代配方。

## 此前的问题

缩放定律（scaling laws，4.1）表明：更多参数 + 更多数据 = 更好的模型，*但*稠密模型的代价随其参数量增长 —— 一个 1T 参数的稠密模型每 token 要做 1T 参数量级的 FLOPs，这无法承受。问题是：你能否在 100B 参数模型的*算力*下获得 1T 参数模型的*容量*？

**条件计算（conditional computation）**就是答案：拥有大量参数，但每 token 只*使用*其中少数。这一思路曾被提出（Jacobs 1991、Bengio 2013），但从未在大规模下做好。Shazeer 2017 是第一个干净且可扩展的方案。

## 各论文的成果

### 稀疏 MoE（Shazeer 2017）
- 定义了现代 MoE 层：`N` 个专家、一个在专家上产生 softmax 的路由器、top-`k` 门控、用于探索的**带噪声（noisy）**top-k。
- 引入了**负载均衡损失（load-balancing loss）** —— 一个惩罚专家使用不均的辅助项，没有它训练就会崩溃（少数专家获得全部流量，其余萎缩）。
- 将 LSTM 扩展到 137B 参数（在当时极为庞大），相比稠密模型训练加速 6 倍。

### GShard（2020）
- 将 MoE 引入 Transformer，并且关键是引入**分布式训练**：展示了如何把专家分片到各设备上（每个核一个专家，token 经 all-to-all 送到其被分配的专家），使模型能放进一个 TPU pod。
- 确立了万亿规模*翻译*模型的配方。"GShard"拓扑（专家并行分片）至今仍是每个 MoE 的训练方式。

### Switch Transformer（2021）
- 简化为 **top-1 路由**（每个 token 恰好去到一个专家）。反直觉的是，这比 top-2 *更好*：路由更简单、通信更少，省下的 FLOPs 可以投入更多专家。
- 扩展到 1T 参数，在相同 FLOPs 下预训练比 T5 稠密基线快 4 倍。
- 使 MoE 对通用语言建模（而不仅是翻译）变得*实用*。此后的一切都是改进。

## 工作原理

### MoE 层（替换 FFN）

给定输入 `x ∈ ℝ^{T×d_model}`（注意力子层之后的残差流）：

```
路由器 logits:  g = x · W_g        ∈ ℝ^{T×N}      (W_g ∈ ℝ^{d_model×N})
路由器概率:     p = softmax(g)     ∈ ℝ^{T×N}
选择 top-k:     对每个 token t，选取 p_t 最高的 k 个专家
输出:           y_t = Σ_{i ∈ top-k(t)}  p_t,i · FFN_i(x_t)
```

因此每个 token 由 `N` 个专家中的 `k` 个处理，并按其路由器概率加权。注意力子层**保持不变** —— 只有 FFN 被替换。

**参数 vs FLOPs。** 当有 `N` 个宽度均为 `d_ff` 的专家时，该层拥有 `N ×` 的 FFN 参数，但每个 token 只调用其中 `k` 个，因此每 token 的 FLOPs 是稠密等价物的 `k/N ×`。一个典型配置：`N=8, k=2` → 8× 参数，1× FLOPs（粗略而言 —— 再加上始终开启的共享专家，见下文）。

### 负载均衡（难点所在）

路由器通过 softmax 可微，但如果专家 3 在训练早期获得略多流量，它学得更快 → 获得更多流量 → 一个反馈回路使其他专家训练不足（"专家坍塌（expert collapse）"）。有两种修复方法：

1. **辅助损失（auxiliary loss）**（Shazeer 2017、Switch、GShard）。添加一个最小化各专家流量方差的项：
   ```
   L_aux = N · Σ_i  f_i · P_i
   ```
   其中 `f_i` = 被路由到专家 `i` 的 token 比例，`P_i` = 专家 `i` 的平均路由器概率。这推动使用趋于均匀。由一个小的系数（如 0.01）加权。它有效，但这是一个干扰梯度的取巧手段，且系数需要调参。

2. **无辅助损失的均衡（auxiliary-loss-free balancing）**（DeepSeek-V3，3.1）。不添加损失。而是用一个与各专家近期平均使用量成正比的项来**偏置每个专家的路由器得分**：被大量使用的专家得到负偏置（于是更少 token 选它），使用不足的专家得到正偏置。该偏置是一个滑动统计量，而非可被梯度训练的参数。这在不产生任何损失项梯度干扰的情况下实现均衡。它是 2024 年以后的默认做法。

### 共享专家理念（DeepSeekMoE 2024）

原始 MoE 的一个微妙问题：路由器会把相似 token 路由到同一专家，但*所有* token 都需要一些"通用"处理（基础语法、高频词知识）。在纯路由下，这些通用知识要么在各专家间重复（浪费容量），要么分布不均。

**DeepSeekMoE 的修复**：保持一个（或少数几个）专家**始终开启** —— 即"共享专家" —— 并只路由*专精*计算：

```
y_t = SharedFFN(x_t)  +  Σ_{i ∈ top-k(t)}  p_t,i · RoutedFFN_i(x_t)
```

共享专家处理通用模式；被路由的专家真正专精。经验上这能在每活跃 FLOP 上带来更好的质量，是 DeepSeek-V2/V3、Qwen2.5-MoE、GLM-4.5 等的配方。

### 细粒度专家（DeepSeekMoE 的另一个理念）

不用 `N=8` 个胖专家，改用 `N=64` 个小专家（每个 `1/8` 大小）并路由到其中 `k=8` 个。总参数和活跃参数相同，但组合更多 → 更细粒度的专精。常与共享专家结合使用。

## 架构对比

| 设计 | 专家 | 每 token 激活 | 负载均衡 | 每 FLOP 质量 | 用于 |
|---|---|---|---|---|---|
| 稠密 FFN | 1 | 1 | 不适用 | 1.0×（基线） | 小模型、稠密 Llama/Qwen |
| 稀疏 MoE（Shazeer / Switch） | N（如 64） | top-1 或 top-2 | 辅助损失 | 好 ~2–4× | Switch、GShard、Mixtral |
| **共享 + 细粒度 MoE** | 共享 + N 个小的被路由专家 | 共享 + top-k | **无辅助损失（DeepSeek）** | **最佳** | **DeepSeek-V2/V3、Qwen2.5-MoE、GLM-4.5** |

## 为何重要 / 影响

- **MoE 是旗舰模型以可承受的训练/服务成本达到 100B–1T+ 参数的方式。** DeepSeek-V3 为 671B 总量 / 37B 活跃；Qwen2.5-MoE 类似；GLM-4.5 处于这一量级。没有 MoE，一个 671B 的稠密模型在训练或服务上都得不偿失。
- **"条件计算"的论点已成为主流。** 它不仅用于 FFN —— 同一理念（路由到参数子集）出现在长上下文注意力中（MiniMax-01 的滑动窗口 + 全局专家，3.5）、MoE *视觉*模型中，以及推理路由中（"调用哪种技能"）。
- **DeepSeek 的两项改进** —— 共享专家和无辅助损失均衡 —— 是 2024 年被模仿最多的 MoE 理念。它们使 MoE 足够*可靠*，能在开源旗舰中部署。从 Switch（2021）到 DeepSeek-V3（2024）的主线是"让路由既更智能（共享专家）又更稳定（无辅助损失）"。

## 复现 / 验证说明

- Switch Transformer 在相同 FLOPs 下相对稠密模型的加速在开源复现中可复现。
- DeepSeekMoE 的共享专家改进在小规模消融中可复现；无辅助损失均衡的稳定性优势在没有大规模训练时较难验证，但已发表的配方（以及大家都采用了它们这一事实）是强有力的证据。
- 一个持续存在的注意事项：MoE 模型比稠密模型**更难服务**（所有专家都必须在内存中；专家并行增加通信）。2024 年一些"我们以稠密方式服务它"的说法（例如有报道称 Mixtral 在某些部署中被蒸馏为稠密模型）是真实的权衡，而非对 MoE 理念的否定。

## 图表

- [`mixture-of-experts.svg`](../../assets/svg/mixture-of-experts.svg) —— 稠密 FFN、稀疏 MoE、共享专家 MoE 的对比，以及两种负载均衡方法。

## 本仓库中的相关内容

- 被替换的 FFN：[Transformer 解剖（1.0）](../../01-foundations/02-transformer-anatomy/)、[SwiGLU（2.2）](../04-activation-functions/)。
- 旗舰模型语境下的 MoE：[DeepSeek V2/V3（3.1）](../../03-lab-architectures/02-deepseek/)、[Qwen（3.3）](../../03-lab-architectures/04-qwen/)、[GLM-4.5（3.6）](../../03-lab-architectures/06-glm/)。
