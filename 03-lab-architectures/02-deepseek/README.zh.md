# DeepSeek — V2（MLA）、V3（MoE+MTP）、R1（推理 RL）、V3.2（DSA）、V4（CSA/HCA）

> **模块 3.1 ⭐** · 贡献了 2024–2026 年被复制最多的架构思想的实验室。
> **多头潜在注意力（MLA）**（V2）是自 GQA 以来最大的注意力重设计；**无辅助损失的 MoE + MTP** 组合（V3）是现代 MoE 方案；**R1** 表明纯 RL（GRPO，无 SFT CoT）可以教会推理；
> **V3.2** 引入 **DeepSeek Sparse Attention（DSA）**；**V4** 引入混合的
> **CSA + HCA** 注意力，加上 **Manifold-Constrained Hyper-Connections（mHC）** 以及 **Muon**
> 优化器，在 V3.2 的 KV 缓存的 10% 开销下实现 1M-token 上下文。

**论文（本地存放于 `./papers/`）：**
- DeepSeek-AI — *DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model*（《DeepSeek-V2：一个强大、经济且高效的混合专家语言模型》），2024。ArXiv [2405.04434](https://arxiv.org/abs/2405.04434)
- DeepSeek-AI — *DeepSeek-V3 Technical Report*（《DeepSeek-V3 技术报告》），2024。ArXiv
  [2412.19437](https://arxiv.org/abs/2412.19437)
- DeepSeek-AI — *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning*（《DeepSeek-R1：通过强化学习激励 LLM 的推理能力》），2025。ArXiv [2501.12948](https://arxiv.org/abs/2501.12948)
- DeepSeek-AI — *DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models*（《DeepSeek-V3.2：推动开源大语言模型的前沿》），2025。
  ArXiv [2512.02556](https://arxiv.org/abs/2512.02556)
- DeepSeek-AI — *DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence*（《DeepSeek-V4：迈向高效的百万 token 上下文智能》），
  2026。ArXiv [2606.19348](https://arxiv.org/abs/2606.19348)
- Z. Z. Ren et al. — *DeepSeek-Prover-V2: Advancing Formal Mathematical Reasoning via Reinforcement Learning for Subgoal Decomposition*（《DeepSeek-Prover-V2：通过面向子目标分解的强化学习推进形式化数学推理》），2025。ArXiv
  [2504.21801](https://arxiv.org/abs/2504.21801)

**示意图：**
- [MLA](../../assets/svg/deepseek-mla.svg) —— 低秩 KV 压缩机制
- [MTP](../../assets/svg/deepseek-mtp.svg) —— 多 token 预测

---

## TL;DR —— 三篇论文，三个四处传播的思想

| 论文 | 核心思想 | 为何重要 |
|---|---|---|
| **V2**（2024 年 5 月） | **Multi-head Latent Attention（MLA）** —— 缓存一个微小的低秩潜在向量，而非完整的 K、V | 相比 MHA 减少 ~10–20× KV 缓存，无质量损失；自 GQA（2.4）以来最大的注意力变革 |
| **V3**（2024 年 12 月） | **无辅助损失的 MoE 负载均衡** + **Multi-Token Prediction（MTP）** + 共享/细粒度专家 | 可靠的 MoE 方案；671B 总量 / 37B 激活，在约 2.8M H800 小时上训练（异常便宜） |
| **R1**（2025 年 1 月） | **GRPO** RL，*无*任何 SFT-on-human-CoT → 涌现式推理；再蒸馏到小稠密模型 | 证明推理可由纯 RL 激发，而非模仿；重置了该领域对推理的方法 |
| **V3.2**（2025 年 12 月） | **DeepSeek Sparse Attention（DSA）** + 扩展的 RL 框架 + 大规模智能体任务合成 | 自 MLA 以来 DeepSeek 首次注意力重设计；RL 扩展到与 GPT-5 可比的推理（V3.2-Speciale = IMO/IOI 金牌） |
| **V4**（2026 年 6 月） | **混合 CSA + HCA 注意力** + **Manifold-Constrained Hyper-Connections（mHC）** + **Muon 优化器**；1M 上下文为 V3.2 KV 缓存的 10% | 两个 MoE（V4-Pro 1.6T/49B，V4-Flash 284B/13B）；32T+ token；常规 1M-token 服务。*服务层：DSpark spec-decode drafter（→ 5.4）* |

先读 V2（MLA），然后是 V3（在 V2 的架构之上 + 增加 MoE + MTP），接着是 R1（关于*训练*而非架构，在模块 4.4 中更深入讲解），然后是 V3.2（2025 年 12 月的注意力 + RL 规模更新），最后是 V4（2026 年 6 月的效率 + 1M 上下文更新）。

---

## DeepSeek-V2 — Multi-head Latent Attention（MLA）

### 它的成果

- 引入了 **MLA**，在*质量相当*的情况下将 KV 缓存相比 MHA 减少约 10–20×（相比 GQA 减少约 2–5×）——是自 GQA 本身以来，首个在质量/缓存权衡上击败 GQA 的注意力变体。
- 将 MLA 与**细粒度 + 共享专家的 MoE**（DeepSeekMoE 方案，2.5）结合，发布了一个 236B 总量 / 21B 激活的 MoE，以一小部分成本匹配了大得多的稠密模型。
- 将 DeepSeek 定位为一个发布真正新颖架构的实验室，而非仅仅是工程。

### MLA 如何工作

**核心思想。** 在 MHA/GQA 中，你为每个 token 缓存完整的 `K` 和 `V` 向量，总大小为 `2 · n_kv · d_kv` 个浮点数。DeepSeek 的观察：*联合的* KV 表示是低秩的——你可以把它压缩成一个维度为 `d_c ≪ n_kv·d_kv` 的、小得多的潜在向量 `c_KV`，只缓存 `c_KV`，并在需要时即时重建 `K, V`。

```
down-project:   c_KV  = W_DKV · x        ∈ ℝ^{d_c}           (缓存这个，很小)
up-project:     K = W_UK · c_KV,  V = W_UV · c_KV            (在计算时重建)
```

因此每个 token 的缓存从 `2·n_kv·d_kv`（例如 2048）降到 `d_c`（例如 512）——在此规模上是 4× 的削减，且该比值随 `n_kv·d_kv` 增长而改善。

**吸收技巧（为何它快，而不仅仅是小）。** 朴素做法是从 `c_KV` 重建 `K, V` 再计算注意力——但这会把压缩掉的东西又物化出来。技巧是：把升投影矩阵折叠进 `Q` 和输出投影：

```
softmax(Q Kᵀ) V  =  softmax( Q (W_UK c_KV)ᵀ ) (W_UV c_KV)
                 =  softmax( (Q W_UK) c_KVᵀ ) (W_UV c_KV)
                   ^^^^^^^^^^^^                 ^^^^^^^^^^
                   把 W_UK 吸收进 Q             把 W_UV 吸收进输出投影
```

因此在解码时，你只需预计算一次 `Q' = Q·W_UK`，然后注意力**直接从缓存的 `c_KV`** 计算，再也不必物化 `K` 或 `V`。KV 缓存真正就只是那个潜在向量。

**RoPE 的复杂之处（微妙的部分）。** RoPE（2.3）按依赖位置的角度旋转 `Q` 和 `K`。吸收技巧要求 `K = W_UK · c_KV`，但 RoPE 是在*之后*施加的：实际的键是 `RoPE(W_UK · c_KV)`。旋转不与任意线性映射交换，因此 `RoPE(W_UK · c_KV) ≠ W_UK · RoPE(c_KV)`——当 RoPE 挡在中间时，你无法把 `W_UK` 吸收进 `Q`。

DeepSeek 的解决方案：**把 RoPE 解耦到一条单独的、微小的路径中。** 保留一个每 token 的"位置键"`k_pe = RoPE(W_KR · x)`，把位置信息带到低秩压缩之外。缓存 `(c_KV, k_pe)`。完整的键是拼接 `K = [W_UK · c_KV ; k_pe]`。`k_pe` 部分很小（几个 `d_h` 浮点数），所以缓存仍由压缩的 `c_KV` 主导。位置信息搭便车于这条未压缩的尾部。

这正是那种看起来像 hack、但实际上*承重*的细节：没有它，MLA 无法使用 RoPE，而 RoPE 是通用的位置编码（PE）（2.3）。这个解耦正是让 MLA + RoPE 能够组合的原因。

### 架构对比（V2 对比 Llama/Qwen 基线）

| 组件 | Llama / Qwen 基线 | **DeepSeek-V2** |
|---|---|---|
| 注意力 | GQA（2.4） | **MLA**（低秩 KV 潜在向量 + 解耦的 RoPE） |
| FFN | 稠密 SwiGLU（2.2） | **细粒度 + 共享专家 MoE**（2.5） |
| 归一化 | RMSNorm，pre-LN（2.1） | 同上 |
| 位置编码（PE） | RoPE（2.3） | RoPE（解耦到单独的键路径） |
| 负载均衡 | 不适用（稠密） | 辅助损失（V2；在 V3 中被替换） |

---

## DeepSeek-V3 —— 无辅助损失的 MoE + MTP，671B 规模

### 它的成果

- **671B 总量 / 37B 激活**的 MoE，在 14.8T token 上训练，仅用**约 2.788M H800 小时**——大约是同等能力类别模型算力的 1/10。这是头条数字：它粉碎了"前沿模型需要前沿算力"的假设。
- 为 MoE 引入了**无辅助损失的负载均衡**——基于偏置的方案（2.5），它取代了干扰梯度的辅助损失，现已成为默认。
- 增加了 **Multi-Token Prediction（MTP）**——在训练期间每个位置预测多个未来 token，以获得更丰富的训练信号，并在推理时提供一个内置的推测解码草稿头。
- 在许多基准上匹配或击败了 GPT-4o/Claude-3.5；V3 → R1 → R1-distilled 的链条使 DeepSeek 成为 2024 年末 / 2025 年初最具影响力的开放实验室。

### 新组件如何工作

#### 无辅助损失的负载均衡（MoE 的修复）

回顾（2.5），经典的 MoE 均衡是一个辅助损失 `L_aux = N·Σ f_i·P_i`，它把专家使用量推向均匀。问题： 它是一个干扰梯度的 hack， 系数需要调参， 在大的 `N` 下它可能破坏训练稳定性。

DeepSeek-V3 的替代方案：**在路由器 logits 上加一个逐专家的偏置**，其中偏置是*该专家近期使用量的滑动平均*（而非可训练参数）：

```
router_logits_i = (x · W_g)_i  +  b_i
其中 b_i 按如下更新：  b_i ← b_i + γ · (target_usage - actual_usage_i)
```

如果专家 `i` 被过度使用，`b_i` 变为负 → 更少的 token 选它。如果使用不足，`b_i` 变为正 → 更多的 token 选它。这是一个*控制回路*，而非损失——`b_i` 没有梯度流过，所以它不干扰主训练目标。稳定性提升，且调参问题消失。**这是 2024 年以后的 MoE 默认。**

从 Switch（2021）→ DeepSeek-V3（2024）的主线：*让均衡少一点梯度 hack 的味道，多一点反馈控制器的味道*。目标相同，机制干净得多。

#### Multi-Token Prediction（MTP）

标准的 NTP（下一个 token 预测）在每个位置预测后一个 token。MTP 用堆叠在共享主干上的 `D` 个额外浅层"MTP 头"，预测后 `D+1` 个 token：

```
深度 0（主干）:       h_t        →  预测 x_{t+1}
深度 1（MTP 头 1）:   h_t^{(1)}  =  MTPBlock( h_t,        embed(x_{t+1}) )  →  预测 x_{t+2}
深度 2（MTP 头 2）:   h_t^{(2)}  =  MTPBlock( h_t^{(1)},  embed(x_{t+2}) )  →  预测 x_{t+3}
… 直到深度 D  (DeepSeek-V3 用 D=1)
```

每个 MTP 头是一个*单* transformer 层 + 共享的 LM 头，所以相对于主干它很便宜。这些头是**串行**的（深度 `d` 消费深度 `d-1` 的输出和预测的 token `t+d`），这是关键设计选择——它不是 `D` 个独立的头，而是一条链，迫使每个深度以前一个预测为条件。

**为何有用（训练）：**
- 每次主干前向传播获得 `D+1`× 的监督信号 → 更好的数据效率。
- 迫使主干的隐藏状态 `h_t` 包含足够信息去预测后*两*个 token，而非仅一个 → 更丰富、更有规划性的表示。

**为何有用（推理）：**
- MTP 头是用于推测解码的*内置草稿模型*——提议 `D` 个 token，用主干在一次前向中验证。或者，正如 DeepSeek 在标准服务中所做，直接丢掉 MTP 头，只用深度 0 的头（无推理开销）。
- 这种双重用途（训练信号 + 推测解码）正是 MTP 不仅仅是一个训练技巧的原因。

MTP 起源于 Gloeckle 等人 2024 年的工作（[2404.19737](https://arxiv.org/abs/2404.19737)，Meta）；DeepSeek-V3 在旗舰规模上普及了它，GLM-4.5（3.6）也采用了它。

### V3 架构一览

- 61 层，d_model=7168，128 个注意力头（MLA，d_c=512，解耦的 RoPE）
- MoE FFN：1 个共享专家 + 256 个路由专家（top-8 路由），细粒度
- 671B 总参数，每 token **37B 激活**
- MTP 深度 1
- 在 14.8T token 上训练（重度精选、多语言、代码密集）

---

## DeepSeek-R1 —— 通过纯 RL（GRPO）实现推理

R1 主要是一个*训练*故事，在[模块 4.4](../../04-training-and-alignment/04-reasoning/)中深入讲解。与架构相关的摘要：

- **R1-Zero**：将 **GRPO**（Group Relative Policy Optimization，组相对策略优化）RL 直接施加于 V3 基座模型，使用基于准确率的奖励 + 格式奖励，*不对人类书写的思维链做监督微调*。推理行为**涌现**——模型学会生成长长的 `think` 轨迹、自我验证、回溯等，而无需被示范如何做。
- **R1**：在 RL 之前加入少量冷启动 SFT（种子推理数据），以修复 R1-Zero 的可读性/语言混杂问题，然后再做 RL。这是发布的模型。
- **R1-Distilled**：取 R1 的推理输出，将其 SFT 进小稠密模型（Qwen/Llama 1.5B–70B）。蒸馏后的模型表现远超其规模——这是*推理行为*可通过蒸馏迁移的直接证据，即便从零*产生*该行为的方案才是困难的部分。

**GRPO**（无 critic）：标准 PPO 需要一个学习到的价值函数（critic），这对 LLM 而言昂贵且不稳定。GRPO 从对同一提示采样的一*组*响应中估计基线（采样 `G` 个补全，按该组的均值/标准差归一化优势），从而消除 critic。这是让 RL-on-LLM 对 DeepSeek 变得可行的关键工程技巧。

### 架构相关性

R1 使用**未更改的 V3 架构**——它是一套训练方案，而非架构改动。但它具有塑造 2025 年设计的架构*含义*：

- `think…/think` 追踪格式与"推理 token"预算成为首要关注点；模型如今以显式的推理 token 预算进行训练/推理。
- 蒸馏的结果（小稠密模型若从强推理模型蒸馏而来，也能成为强推理模型）重塑了小模型格局——Qwen/Llama 的小模型获得了 R1-distilled 变体。

---

## DeepSeek-V3.2 — DeepSeek Sparse Attention（DSA）+ 扩展的 RL

> 来源：[2512.02556](https://arxiv.org/abs/2512.02556) 的摘要（撰写前已完整阅读）。这是 DeepSeek 2025 年 12 月的更新，也是其自 MLA 以来的首次注意力重设计。

### 它的成果（据摘要）

摘要指出 V3.2"将高计算效率与卓越的推理和智能体性能相协调"，并点名了三项"关键技术突破"：

1. **DeepSeek Sparse Attention（DSA）** —— "一种高效注意力机制，在保留长上下文场景下模型性能的同时，大幅降低计算复杂度。" 这是头条架构贡献：一种来自 DeepSeek 的*新*稀疏注意力，区别于 MLA（V2 的低秩压缩）。MLA 通过低秩投影压缩 KV 缓存（见上文 3.1），而 DSA 通过稀疏性降低*计算复杂度*——这是同一长上下文效率目标的互补两个轴。
2. **可扩展的强化学习框架** —— "通过实施稳健的强化学习协议并扩展后训练算力，DeepSeek-V3.2 的表现与 GPT-5 相当。" 摘要点名了一个高算力变体 **DeepSeek-V3.2-Speciale**，它"超越 GPT-5，并展现出与 Gemini-3.0-Pro 相当的推理水平，在 2025 年国际数学奥林匹克（IMO）和国际信息学奥林匹克（IOI）中均取得金牌成绩。" 这是 RL 扩展论题（4.4，上文 R1）被推到前沿可比的推理。
3. **大规模智能体任务合成流水线** —— "为了将推理整合进工具使用场景"，一个"系统化地大规模生成训练数据的新型合成流水线"，带来"在复杂、交互式环境中泛化与指令遵循稳健性的大幅提升"。这与 Kimi K2（3.7）和 GLM-4.5（3.6）中所见的智能体数据合成 + 环境交互 RL 模式相同——一种 2025 年的趋同。

### 它如何工作（据摘要）

摘要点名了 DSA 并描述了其*效果*（降低复杂度、保留长上下文性能），但**未**给出稀疏模式的定义（例如它是滑动窗口、块稀疏、学习式稀疏，还是混合）。这是一种刻意的来源边界：本模块报告摘要所述内容，不对确切的稀疏机制进行推测。DSA 的定义请参阅已下载的 PDF。

摘要*确实*讲清楚的是其与 MLA 的概念关系：
- **MLA（V2）** 攻击**内存**轴（通过低秩潜在向量降低 KV 缓存大小）。
- **DSA（V3.2）** 攻击**算力**轴（通过稀疏性降低注意力 FLOPs）。
- 两者都保留质量——而 V3.2 对"长上下文场景"的强调表明，DSA 正是让模型即使在被 RL 扩展的推理增加 token 预算时，仍能廉价地服务长上下文的关键。

### 它在课程中的位置

V3.2 是 DeepSeek 自身注意力演化路线的下一步：

```
MLA (V2, 2024) ── 低秩 KV 压缩（内存轴）
   │
   └── DSA (V3.2, 2025) ── 稀疏注意力（算力轴）
```

它也证实了 2025 年的两项跨实验室趋同： 用于推理的扩展 RL**（R1 → V3.2 → Kimi K1.5/K2，均为前沿可比），以及 **智能体数据合成 + 环境 RL** 作为后训练模式（V3.2、Kimi K2、GLM-4.5）。并且 DSA 加入了更广泛的稀疏/线性注意力主题（2.6、3.4、3.5、3.7），成为"让注意力比 O(T²) 更便宜"设计空间中的又一个点。

---

## DeepSeek-V4 —— 混合 CSA/HCA 注意力、mHC、Muon、1M 上下文

> 来源：[2606.19348](https://arxiv.org/abs/2606.19348) 的摘要（撰写前已完整阅读）。这是 DeepSeek 2026 年 6 月的"预览"发布，也是其最激进的长上下文效率更新。

### 它的成果（据摘要）

- 两个 MoE 模型：**DeepSeek-V4-Pro**（1.6T 总量 / 49B 激活）和 **DeepSeek-V4-Flash**（284B 总量 / 13B 激活），"两者均支持一百万 token 的上下文长度。"
- "在超过 32T 多样且高质量的 token 上预训练，随后是一个全面的后训练流水线。"
- **DeepSeek-V4-Pro-Max**（"DeepSeek-V4-Pro 的最大推理努力模式"）"重新定义了开源模型的最先进水平，在核心任务上超越其前代。"
- 头条效率结果："在百万 token 上下文设定下，与 DeepSeek-V3.2 相比，DeepSeek-V4-Pro 仅需**单 token 推理 FLOPs 的 27%**和**KV 缓存的 10%**。" 这正是让"常规"1M-token 支持变得可行的关键（"从而使长程任务与进一步的测试时扩展更加可行"）。
- 检查点发布于 `huggingface.co/collections/deepseek-ai/deepseek-v4`。

### 它如何工作（据摘要）

摘要点名了三项"架构与优化方面的关键升级"：

1. **混合注意力：CSA + HCA。** "一种混合注意力架构，结合 Compressed Sparse Attention（CSA）与 Heavily Compressed Attention（HCA），以提升长上下文效率。" 因此 V4 在混合中运行*两*种互补的高效注意力机制——延续 DeepSeek 自身的注意力演化路线：
   ```
   MLA (V2, 2024) ─ 内存轴（低秩 KV 潜在向量）
     → DSA (V3.2, 2025) ─ 算力轴（稀疏性）
       → CSA + HCA (V4, 2026) ─ 面向 1M 上下文的两种稀疏/压缩变体的混合
   ```
   *（摘要点名了 CSA 和 HCA，但**未**定义它们的确切机制——例如 CSA 是否像 MiniMax 的 MSA 那样是块稀疏，还是结构不同；又或者相对于 MLA 的低秩压缩，"重度压缩"意味着什么。本模块不作推测；CSA/HCA 的定义请参阅 PDF。）*

2. **Manifold-Constrained Hyper-Connections（mHC）。** 它们"增强常规的残差连接"。这是对残差流（1.0）的修改——残差流是 pre-LN（2.1）保持干净的主干。"Hyper-Connections"暗示学习式的、可能是多输入的跳跃连接（一个 token 的输出可能依赖于多个更早的层，而非仅紧邻的前一层），而"流形约束（manifold constraint）"推测是对所学混合进行正则化。*（同样，摘要点名了该技术但未给出其确切形式；请参阅 PDF。）*

3. **Muon 优化器。** "Muon 优化器，用于更快的收敛和更大的训练稳定性。" 这值得注意：Muon 正是 Kimi K2 所构建的同一优化器家族（加上其 QK-clip 加法 → MuonClip，3.7）。V4 直接采用了 Muon。两家独立的实验室（DeepSeek、Moonshot）如今都在旗舰规模上使用 Muon 变体优化器，这是 Muon 正在 2026 年前沿训练中取代 AdamW 的有力证据。

### 它在课程中的位置

V4 是 DeepSeek 注意力效率路线（MLA → DSA → CSA/HCA）的集大成，并证实了两项 2026 年的跨实验室趋同：
- **Muon 优化器的采用**（DeepSeek V4 + Kimi K2 的 MuonClip）——优化器层面的创新是 2026 年的一个真实趋势，而非仅仅是 Moonshot 的一次性举措。
- **面向 1M 上下文的混合稀疏/压缩注意力** —— V4 的 CSA+HCA、MiniMax-M3 的 MSA（见下文），以及 Kimi Linear 的 KDA+MLA（3.7），都是"组合两种廉价注意力机制来服务百万 token 上下文"的变体。三家实验室，同一目标，不同机制。

10%-of-V3.2 KV 缓存这一数字是最惊人的具体结果：它意味着 V4 在 V3.2 已经压缩的缓存之上又削减了约 10×——长上下文效率的故事尚未饱和。

> **服务交叉引用。** V4 服务系统搭载了 **DSpark**——DeepSeek 的生产级推测解码草稿器（Cheng 等人，2026）——它取代了 MTP-1 服务基线，并在真实流量下将每用户生成加速 60–85%（V4-Flash）/ 57–78%（V4-Pro）。DSpark 是一项*服务系统*贡献（一个草稿器），而非 V4 基座架构的改动；`DeepSeek-V4-Flash-DSpark` / `DeepSeek-V4-Pro-DSpark` 检查点是*与* V4 基座模型协同部署的 DSpark 草稿器。其在[模块 5.4（推测解码）](../../05-inference-and-serving/04-speculative-decoding/)中讲解。

---

## DeepSeek-Prover-V2 —— 用于形式化定理证明的 RL（侧栏）

> 来源：摘要可获取（经 arXiv API 验证，[2504.21801](https://arxiv.org/abs/2504.21801)）。作为 DeepSeek RL 方案的一个专门应用收录。

Prover-V2 将 R1 风格的 RL 方法（面向子目标分解的强化学习）应用于*形式化数学推理*（在 Lean 中做定理证明）。这是一个领域特定的演示，表明极简 RL 方案（4.4）能从聊天推理泛化到可验证的形式化领域。它并非旗舰架构；收录它是为了 DeepSeek 谱系的完整性，并作为通往形式化推理子领域的桥梁。

---

## 为何 DeepSeek 重要 / 遗产

- **MLA 是 2024 年的注意力创新。** 它是自 GQA（2.4）以来首个实质性地推动质量/缓存帕累托前沿的东西，而解耦 RoPE 的技巧是"低秩压缩 + 旋转位置编码无法朴素组合"这一问题的典范解。预计 2025 年以后的长上下文模型会采用 MLA 或 MLA 变体。
- **V3 方案是开放旗舰模板。** MLA + 共享/细粒度 MoE + 无辅助损失均衡 + MTP，在约 1/10 预期算力下训练。GLM-4.5（3.6）明确遵循该模板；Qwen2.5-MoE 和 Llama-4 是邻近的。
- **R1 重置了推理领域。** "纯 RL → 涌现式推理，再蒸馏"如今是默认的推理训练叙事，取代了"收集海量人类 CoT 语料 + SFT"的做法。每个实验室 2025 年的推理模型都是 R1 谱系的工作。

## 复现 / 验证说明

- MLA 的缓存减少按构造即可验证（它是一个维度论证）。质量匹配 MHA 的声明在公开的消融中可复现。
- V3 的训练成本数字（约 2.788M H800 小时）是*自述（未经第三方验证）*的，且引人注目；请将其视为可信但未经第三方验证。其能力可通过开放权重验证。
- R1-Zero 的"推理从纯 RL 中涌现"在开源复现中精神上可复现，尽管确切的涌现行为对奖励设计和基座模型敏感。蒸馏模型的能力可直接验证（开放权重）。

## 图

- [`deepseek-mla.svg`](../../assets/svg/deepseek-mla.svg) —— MHA/GQA 对比 MLA：降投影、缓存、吸收技巧、解耦 RoPE 的解法。
- [`deepseek-mtp.svg`](../../assets/svg/deepseek-mtp.svg) —— NTP 对比 MTP：深度堆叠的头与训练/推理的双重用途。

## 本仓库中的相关内容

- 前置知识：[GQA/MQA（2.4）](../../02-architecture-innovations/03-attention-efficiency/)、[MoE（2.5）](../../02-architecture-innovations/05-mixture-of-experts/)、[RoPE（2.3）](../../02-architecture-innovations/01-positional-encoding/)。
- R1 的训练故事深入讲解：[推理（4.4）](../../04-training-and-alignment/04-reasoning/)。
- GLM 所采用的模板：[GLM-4.5（3.6）](../06-glm/)。
