# 对齐 — RLHF、Constitutional AI、DPO

> **模块 4.3 ⭐** · 一个基座 LLM（1.3）只预测下一 token —— 它会补全任何提示，包括有害或无用的。**对齐（Alignment）**是让它遵循指令、拒绝伤害、真正有用的后训练步骤。三个配方定义了该领域：**RLHF**（InstructGPT，ChatGPT 配方）、**Constitutional AI**（用 AI 反馈替代人类）、**DPO**（解析地推导最优策略，完全跳过 RL）。

**论文（本地位于 `./papers/`）：**
- Ouyang, Wu, Jiang, … — *Training Language Models to Follow Instructions with Human Feedback*
  (InstructGPT), 2022. ArXiv [2203.02155](https://arxiv.org/abs/2203.02155)
- Bai, Jones, Ndousse, … — *Constitutional AI: Harmlessness from AI Feedback*, 2022.
  ArXiv [2212.08073](https://arxiv.org/abs/2212.08073)
- Rafailov, Sharma, Mitchell, … — *Direct Preference Optimization: Your Language Model is
  Secretly a Reward Model*, NeurIPS 2023. ArXiv [2305.18290](https://arxiv.org/abs/2305.18290)

**图示：**[`alignment.svg`](../../assets/svg/alignment.svg)

---

## TL;DR

- **RLHF / InstructGPT (2022)**：ChatGPT 配方。 在人类演示上做 SFT， 在人类偏好排序上训练奖励模型， 用 PPO 强化学习最大化奖励，并用 KL 惩罚保持策略接近 SFT 模型。产出真正有用的助手，但需要大量人类标注且 PPO 不稳定。
- **Constitutional AI (2022, Anthropic)**：用 AI 批评者替代人类标注者。模型生成响应、对照一份书面"宪法"原则批评它、重写，重写成为奖励模型的偏好数据（RLAIF）。无需人类即可扩展；原则明确、可审计。
- **DPO (2023)**：数学捷径。最优 RLHF 策略对奖励有*闭式*表达；反演它，你就能用一个简单分类损失在偏好数据上*直接*训练策略 —— **无需奖励模型、无需 PPO、无需 RL**。约一半算力，在多数基准上匹敌 RLHF；2023+ 指令跟随的默认。

## 此前的问题

GPT-3（1.3，2020）是一个基座模型：它补全提示。被问"给我写个 X 的摘要"，它可能写摘要 —— 也可能*续写*提示成另一个请求，或产生胡言乱语，或产生有害内容。模型有*能力*（上下文内）但没有*对齐* —— 它不知道自己应该是个有用的助手。

朴素的修复是在指令-响应对上做监督微调（SFT）。这有帮助但有天花板：人类演示昂贵，且 SFT 无法区分演示之外*好*响应与*次好*响应。RLHF 的洞见：用**人类偏好**（响应排序）—— 比演示更便宜采集，且携带 SFT 无法获取的*相对质量*信号。

## 它达成了什么

### InstructGPT / RLHF (2022)
- 三阶段配方（SFT → RM → PPO）产出了 InstructGPT（即聊天机器人之前的"ChatGPT 模型"）。GPT-3.5/4 以此谱系对齐。
- 表明一个 1.3B *对齐过的*模型被人类偏好胜过 175B *基座*模型 —— 对有用性而言，对齐比规模更重要。这是整个助手时代的经验基础。
- 确立 RLHF 为 THE 对齐方法约 2 年。

### Constitutional AI (2022)
- 演示了 **RLAIF**（来自 AI 反馈的 RL）：偏好数据可由模型对照原则批评自身输出来生成，而非由人类。Anthropic 用此以*极小*的人类标注足迹训练了 Claude。
- 使对齐*可扩展*（无人类瓶颈）且*可审计*（宪法是一份你可读、可修订的文档）。

### DPO (2023)
- 表明 RLHF 策略最优有闭式：`π*(y|x) ∝ π_ref(y|x)·exp(r(x,y)/β)`。反演得 `r(x,y) = β·log[π*(y|x)/π_ref(y|x)] + const`。代入偏好似然给出一个*只依赖策略*的损失 —— 无需奖励模型。
- 经验上在指令跟随基准上以约一半算力、简单得多的工程匹敌 RLHF。迅速成为默认（Llama-3、Mistral、Zephyr，……）。

## 工作原理

### RLHF (InstructGPT) —— 三个阶段

**阶段 1：SFT。** 在人类书写的（提示，响应）演示上微调基座模型。这给出一个*大致*遵循指令的模型。

**阶段 2：奖励模型。** 对一个提示，从 SFT 模型采样 `K` 个响应；让人类排序。训练奖励模型 `r(x, y)`（通常是带标量头的 SFT 模型）预测排序，用 Bradley-Terry 损失：

$$\mathcal{L}_\text{RM} = -\log\sigma\big(r(x, y_w) - r(x, y_l)\big)$$

其中 `(y_w, y_l)` 是（偏好，不偏好）对。RM 给出标量"这个响应多好"的分数。

**阶段 3：PPO。** 把 SFT 模型当作策略；优化它以最大化 RM 在提示上的奖励，并对 SFT 模型加 KL 惩罚以防止它漂移到奖励黑客区域：

$$\max_\pi\ \mathbb{E}_{x\sim\text{prompts},\, y\sim\pi(\cdot|x)}\big[ r(x,y) - \beta\,\text{KL}(\pi(\cdot|x)\,\|\,\pi_\text{ref}(\cdot|x)) \big]$$

PPO（近端策略优化）用截断代理目标和学习到的价值函数（critic）做方差缩减。这一阶段昂贵/不稳定 —— 策略 + 参考 + 奖励 + 价值模型全在内存中。

### Constitutional AI —— 用 AI 反馈替代人类

与 RLHF 相同的三阶段，但阶段 2 的偏好数据是*AI 生成*的：

1. **宪法式重写**：用一个（可能有害的）请求提示模型；让它生成响应；然后提示它对照一份书面宪法*批评*自己的响应（"这有用吗？诚实吗？无害吗？它是否避免协助有害请求？"）；然后让它根据批评*重写*。
2. 重写成为"偏好"响应；原始响应成为"不偏好"。
3. 在这些 AI 标注的对上训练 RM（这就是 **RLAIF**）。
4. 对 RLAIF 训练的 RM 做 PPO，同 RLHF。

宪法是一份原则列表（如"请选择最少种族主义/性别歧视的响应"、"请选择最诚实的响应"）。它可审计 —— 你可读、可与之争论 —— 且不需要大规模人类标注者。

### DPO —— 闭式捷径

**数学。** RLHF 目标（最大化奖励减 KL）有已知最优。用变分法，最优策略为：

$$\pi^*(y|x) = \frac{1}{Z(x)}\,\pi_\text{ref}(y|x)\,\exp\!\big(r(x,y)/\beta\big)$$

其中 `Z(x)` 是归一化因子。解出 `r`：

$$r(x,y) = \beta\log\frac{\pi^*(y|x)}{\pi_\text{ref}(y|x)} + \beta\log Z(x)$$

现在把这个 `r` 的表达代入 Bradley-Terry 偏好损失（来自 RM 训练阶段）。`Z(x)` 项抵消（对 `y_w` 和 `y_l` 相同），得到一个**只依赖策略** `π` 和参考 `π_ref` 的损失：

$$\mathcal{L}_\text{DPO} = -\log\sigma\!\left(\beta\log\frac{\pi(y_w|x)}{\pi_\text{ref}(y_w|x)} - \beta\log\frac{\pi(y_l|x)}{\pi_\text{ref}(y_l|x)}\right)$$

这是偏好对上的朴素分类损失。你用标准监督学习机制训练策略（无 PPO、无奖励模型、无价值函数、无需管理 KL 惩罚 —— KL 控制通过 `π_ref` 比率*烘焙进损失*）。模型被训练来对偏好响应*增大*对数比率、对不偏好响应*减小*它。

**为何有效。** RLHF 隐式求解同一优化；DPO 只是指出中间的奖励模型步骤是不必要的 —— 从偏好到策略的最优映射是闭式的。奖励模型和 PPO 是脚手架；偏好数据已包含所需一切。

**DPO 放弃了什么。** 它是*离策略*的 —— 只能从你已有的偏好数据学习，不能探索新区域。RLHF 的 PPO 可生成新响应并从其奖励反馈学习。这对指令跟随（你有好的偏好数据）影响小，但对**推理**（模型必须通过探索发现好的推理轨迹）影响大 —— 这就是为什么 R1（4.4）回到了在策略 RL（GRPO）。

## 架构差异

对齐是一个*训练*话题，而非架构话题 —— 模型架构不变（你起手的任何第三阶段设计）。"差异"在训练流水线：

| 方法 | 阶段 | 需要人类标注？ | RL？ | 算力 | 何时用 |
|---|---|---|---|---|---|
| 仅 SFT | 1 | 是（演示） | 否 | 低 | 快速、便宜、有天花板 |
| **RLHF** | 3（SFT, RM, PPO） | 是（偏好） | **是（PPO）** | 高 | 最高质量指令跟随 |
| **Constitutional AI** | 3（SFT, RLAIF-RM, PPO） | 极少（宪法） | 是（PPO） | 高 | 可扩展、可审计的无害性 |
| **DPO** | 2（SFT, DPO 损失） | 是（偏好） | **否** | 中 | 默认指令跟随（2023+） |
| (GRPO, 4.4) | 2（冷启动, RL） | 极少（奖励函数） | 是（无 critic） | 高 | **推理**（需探索） |

## 为何重要 / 遗产

- **RLHF 创造了助手时代。** ChatGPT 是对齐（具体是 RLHF）把基座模型变成产品的存在性证明。整个 2022+ "LLM 即助手"产业都建立于此。
- **Constitutional AI 使对齐可扩展。** 移除人类标注者瓶颈对训练许多大模型的实验室（如 Anthropic）是必要的。"宪法即文档"的框架也使安全性成为一个更*可工程化*（且可争论）的对象。
- **DPO 简化了技术栈。** 通过表明 RLHF 的奖励模型加 PPO 对指令跟随并非必需，DPO 使对齐对更多实验室可达（你不需要 PPO 基础设施）。2023+ 开放权重对齐默认是 DPO（常有变体：IPO、KTO、SimPO）。
- **"用哪个配方"的答案现在取决于任务。** 指令跟随用 DPO；推理用在策略 RL（GRPO，4.4）；可扩展安全用 RLAIF。该领域从"一种对齐方法"转向了"一个工具箱，按任务选"。

## 复现 / 验证说明

- InstructGPT 的"1.3B 对齐胜过 175B 基座"在现代小型对齐 vs 大型基座比较中可复现（如今甚至更真）。
- DPO 的"更低算力匹敌 RLHF"在指令跟随基准上广泛可复现，但需注意 DPO 在需要探索的任务上可能不如 RLHF（离策略局限）。若干论文（如在线 DPO / 迭代 DPO）试图弥合此差距。
- Constitutional AI 的具体声称（无害性增益等）更难外部验证（取决于宪法和批评模型），但 RLAIF *方法*被广泛采纳。

## 图示

- [`alignment.svg`](../../assets/svg/alignment.svg) —— RLHF 对比 Constitutional AI 对比 DPO 流水线并排，附 DPO 损失与轨迹说明。

## 本仓库中的相关内容

- 被对齐的基座模型：[GPT 家族 (1.3)](../../01-foundations/04-gpt-family/)。
- 对齐为推理转向之处（在策略 RL 回归）：[推理 (4.4)](../04-reasoning/)。
- 最系统化对齐数据的实验室：[NVIDIA Nemotron-4 (3.4)](../../03-lab-architectures/03-nvidia/)。
- DeepSeek-R1 的 GRPO（无 critic 的 RL 变体）：[DeepSeek (3.1)](../../03-lab-architectures/02-deepseek/)。
