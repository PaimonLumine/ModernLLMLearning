# 缩放定律 — Kaplan (2020) 与 Chinchilla (2022)

> **模块 4.1 ⭐** · 告诉你*如何*花费固定算力预算的经验框架：多大的模型、多少数据、训多久。Kaplan 奠基了该领域；Chinchilla 纠正了它；2024+ 的"过训练"转向将其从训练最优重新定义为服务最优。

**论文（本地位于 `./papers/`）：**
- Kaplan, McCandlish, Henighan, … — *Scaling Laws for Neural Language Models*, 2020.
  ArXiv [2001.08361](https://arxiv.org/abs/2001.08361)
- Hoffmann, Borgeaud, Mensch, … — *Training Compute-Optimal Large Language Models*
  (Chinchilla), 2022. ArXiv [2203.15556](https://arxiv.org/abs/2203.15556)

**图示：**[`chinchilla-scaling.svg`](../../assets/svg/chinchilla-scaling.svg)

---

## TL;DR

训练一个 Transformer 的算力成本为 `C ≈ 6·N·D`（FLOPs，其中 `N` = 参数量，`D` = 训练 token 数）。缩放定律的核心问题：在固定 `C` 下，你应如何在 `N`（更大的模型）和 `D`（更多数据）之间分配？

- **Kaplan (2020)**：损失是平滑的幂律 `L(N, D)`。他们的解读：`N` 比 `D` 扩展得更快。这催生了 GPT-3（175B 参数，仅约 1.7 tokens/param）。
- **Chinchilla (2022)**：用正确的逐 `(N,D)` 学习率调度和修正后的 FLOP 核算重新实验。发现：**`N` 和 `D` 应同等扩展** —— 计算最优点约为**每参数 20 个 token**。GPT-3 严重欠训练；Chinchilla 70B 以更少算力击败 GPT-3 175B。
- **2024+（过训练转向）**：Chinchilla 优化的是*训练*算力，但部署的模型会被*服务*数十亿次 → 推理主导成本。因此各实验室现在把更小的模型**过训练到远超 Chinchilla**（Llama-3-8B 在约 1875 tokens/param 上训练！），以更便宜的推理换取接近前沿的质量。定律没破；优化目标变了。

## 此前的问题

2020 年前，"我的模型该多大 / 多少数据"靠直觉和小型研究来回答。Kaplan 的贡献是表明损失作为 `(N, D, C)` 的函数是*可预测的* —— 你可以从 small-scale 外推来规划一次训练运行。正是这一点使 GPT-3→Chinchilla→Llama-3 的进程成为理性的而非瞎猜。

## 它达成了什么

### Kaplan (2020)
- 确立测试损失 `L` 在 `N`、`D`、`C` 上随许多个数量级呈幂律衰减，无饱和迹象。这是"只管扩大规模"的绿灯。
- 提供了一份配方（按其解读）：固定算力下，分配给 `N` 的比 `D` 多。直接催生了 GPT-3 的 175B 参数 / 约 300B token 配置。

### Chinchilla (2022)
- 从 70M 到 16B 参数、5B 到 400B token 训练了约 400 个模型，**每个 (N, D) 目标都配以调优过的学习率调度**（Kaplan 用单一调度，这偏置了结果）。
- 找到计算最优分配：`N* ∝ C^{0.5}`、`D* ∝ C^{0.5}` —— 即**同等扩展**，约 20 tokens/param。
- 训练了 **Chinchilla**（70B 参数，1.4T token，约 20 tok/param）以验证：它在多数基准上以更少算力击败 GPT-3（175B，约 1.7 tok/param）。这是 GPT-3 欠训练、更小且训练良好的模型胜出的存在性证明。

## 工作原理 —— 公式

### Kaplan 的联合缩放定律

$$L(N, D) = \left(\frac{N_c}{N}\right)^{\alpha_N} + \left(\frac{D_c}{D}\right)^{\alpha_D} + L_\infty$$

其中 `L_∞` 是不可约损失（自然文本的熵），`N_c, D_c` 是常数，指数 `α_N ≈ 0.076`、`α_D ≈ 0.095`（Kaplan 的拟合）。损失分解为一个"参数受限"项和一个"数据受限"项。

算力预算为 `C = 6·N·D`（6 = 每 token 每参数 2 前向 + 4 反向）。在固定 `C` 下最小化 `L` 给出最优 `N*(C), D*(C)` —— Kaplan 的拟合说 `N*` 增长比 `D*` 快。

### Chinchilla 的修正定律

$$L(N, D) = E + \frac{A}{N^\alpha} + \frac{B}{D^\beta}, \quad \alpha \approx 0.34,\ \beta \approx 0.28,\ \alpha/\beta \approx 1.22$$

在 `C = 6·N·D` 下最小化：

$$N^*(C) \propto C^{0.5}, \quad D^*(C) \propto C^{0.5}, \quad \Rightarrow \quad D^*/N^* \approx 20$$

与 Kaplan 的差异源于 逐 `(N,D)` 的学习率调度（Kaplan 的单一调度惩罚了数据受限的 regime，使 `D` 看起来比实际更不值），以及 修正后的 FLOP 核算。方法论上的教训 —— *在拟合缩放定律时，让学习率调度匹配你的 (N, D) 目标* —— 与数值结果同样重要。

### 2024 过训练转向

Chinchilla 最小化的是*训练*算力以达目标损失。但一个部署模型的总成本是：

$$\text{TotalCost} \approx \underbrace{C_\text{train}}_{\text{一次性}} + \underbrace{N \cdot D_\text{serve}}_{\text{每次查询，对数十亿次查询求和}}$$

当 `D_serve`（模型生命周期内生成的总 token 数）巨大时，第二项主导，且它*正比于 `N`*。因此你想要**小 `N`** 以获得廉价服务，即使代价是更多训练。策略：

- 选一个比 Chinchilla 最优更小的 `N`。
- 在远超 20 tokens/param 上训练它（过训练）以恢复损失的质量。
- 结果：一个易于服务、质量接近前沿的小模型。

示例（来自开放模型卡）：

| 模型 | 参数 | 训练 token | token/参数 | 对比 Chinchilla |
|---|---|---|---|---|
| GPT-3 | 175B | ~300B | ~1.7 | 欠训练（Kaplan 时代） |
| Chinchilla | 70B | 1.4T | ~20 | 计算最优 |
| Llama-2-70B | 70B | 2T | ~29 | 略过 |
| Llama-3-70B | 70B | 15T | ~214 | ~10× 过训练 |
| Llama-3-8B | 8B | 15T | ~1875 | ~90× 过训练 |

8B 的数字最惊人：在 15T token 上训练一个 8B 模型远超 Chinchilla，但所得模型服务便宜，且与大得多的计算最优模型有竞争力。这是 2024 年"小型高效旗舰"模型的默认做法。

### 计算最优 vs. Chinchilla vs. 过训练 —— 决策

| Regime | 何时用 | 原因 |
|---|---|---|
| 计算最优（Chinchilla） | 一次性训练、不服务、研究 | 最小化达目标损失的训练成本 |
| 过训练小模型 | 高查询量的部署模型 | 服务成本主导；小 `N` 胜出 |
| 欠训练大模型（GPT-3 式） | 2024+ 永不 | 被 Chinchilla 严格支配 |

## 为何重要 / 遗产

- **缩放定律使 LLM 训练变得理性。** 2020 年以来每个训练预算决策都援引这些曲线。没有 Kaplan，没人会押注 GPT-3 的规模；没有 Chinchilla，没人会转向数据密集的训练。
- **"20 tokens/param"的经验法则**是该时代被引用最多的训练启发式，即使过训练取代它成为*目标*（它仍是*下界* —— 2024+ 你不会在少于 20/param 上训练）。
- **方法论可推广。** "在小运行上拟合平滑定律、外推以规划大运行"现在是计算、数据配比、上下文长度、MoE 规模化等的标准 —— 不仅仅是 `(N, D)`。
- **过训练转向重新定义了"最优"。** 一个反复出现的教训：优化目标与定律同样重要。Chinchilla 对*训练*最优；Llama-3 对*服务*"最优"。两者在其各自目标下都正确。

## 复现 / 验证说明

- 两个定律在公开的重新拟合中可复现；Chinchilla 处方（约 20 tok/param）在许多研究中稳健。确切指数随模型家族和数据变化，但*定性*发现（平滑幂律；同等扩展；过训练有助服务）是扎实的。
- "能力随 `N` 涌现"的框架（常与缩放定律关联）后来被 Schaeffer 等人 2023（[2310.13523](https://arxiv.org/abs/2310.13523)）复杂化，他们表明一些"涌现"是不连续指标的假象。请把"能力随规模平滑涌现"视作近似而非精确。
- Llama-3 的 token 计数来自开放模型卡，可间接验证（发布的模型匹配所声称的能力）。

## 图示

- [`chinchilla-scaling.svg`](../../assets/svg/chinchilla-scaling.svg) —— Kaplan 对比 Chinchilla 对比 2024 过训练转向，含 tokens/param 数字。

## 本仓库中的相关内容

- Chinchilla 告诉你如何花预算：[预训练 (4.2)](../02-pretraining/)。
- Google 贡献的架构侧：[Google (3.2)](../../03-lab-architectures/01-google/)。
- GPT-3，欠训练的基线：[GPT 家族 (1.3)](../../01-foundations/04-gpt-family/)。
