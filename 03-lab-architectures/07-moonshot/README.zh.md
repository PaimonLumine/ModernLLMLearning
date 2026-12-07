# Moonshot / Kimi — K1.5, K2, Kimi Linear, K2.5, K3, K3.1 Pro

> **模块 3.7** · Moonshot AI 的 Kimi 家族。**主张以论文摘要/PDF 为来源（撰写前已全文阅读），模型卡来源的主张单独标注。**Kimi 谱系以以下贡献著称：(1) **用于推理的 RL 扩展**（K1.5，与 DeepSeek-R1 同期），(2) 用于稳定大型 MoE 训练的 **MuonClip 优化器与 QK-clip**（K2），(3) **Kimi Delta Attention（KDA）**——论文报告其在公平比较下*优于完整注意力*的线性注意力模块（Kimi Linear），以及 (4) **Kimi K3**——一个 2.8T/104B MoE，结合 KDA、**Attention Residuals（AttnRes）**与 **Stable LatentMoE**，相对 K2 获得约 2.5× 的扩展效率；**K3.1 Pro** 则把 K3 周期性的 Gated MLA 层替换为 **Gated DSA**，以更低成本做长上下文注意力。

**论文（本地位于 `./papers/`）：**
- Kimi Team — *Kimi k1.5: Scaling Reinforcement Learning with LLMs*, 2025。ArXiv
  [2501.12599](https://arxiv.org/abs/2501.12599)
- Kimi Team — *Kimi K2: Open Agentic Intelligence*, 2025。ArXiv
  [2507.20534](https://arxiv.org/abs/2507.20534)
- Kimi Team — *Kimi Linear: An Expressive, Efficient Attention Architecture*, 2025。ArXiv
  [2510.26692](https://arxiv.org/abs/2510.26692)
- Kimi Team — *Kimi K2.5: Visual Agentic Intelligence*, 2026。ArXiv
  [2602.02276](https://arxiv.org/abs/2602.02276)
- Kimi Team — *Kimi K3: Open Frontier Intelligence*, 2026。ArXiv
  [2607.24653](https://arxiv.org/abs/2607.24653)
  本地：[`papers/kimi-team2026-kimi-k3-open-frontier-intelligence.pdf`](./papers/kimi-team2026-kimi-k3-open-frontier-intelligence.pdf)
  *（经 arXiv API 验证；v2 于 2026 年 7 月 27 日提交）*
- Moonshot AI — *Kimi K3.1 Pro* 模型卡，2026。
  [huggingface.co/moonshotai/Kimi-K3.1-Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro)
  *（模型卡未链接 K3.1 Pro 论文；模型卡/技术博客是一手来源，因此 K3.1 Pro 专属声明为**实验室自述，未经论文验证**。）*

> **来源说明。**K2.5 及之前的章节来自逐字摘要。**Kimi K3** 以其摘要与完整 PDF 为依据（已全文阅读）。**Kimi K3.1 Pro** 仅以模型卡为依据，其基准数字从模型卡表格转录并标注。在来源对某细节保持沉默之处，本模块明确说明而非推断。

---

## TL;DR（来自摘要）

| 论文 | 要点（作者自述） |
|---|---|
| **K1.5**（2025 年 1 月） | 一个用于推理的 RL 训练多模态 LLM；"长上下文扩展与改进的策略优化方法是关键要素"；明确*不*依赖 MCTS、价值函数或过程奖励模型。报告与 OpenAI o1 持平（如 77.5 AIME、96.2 MATH-500）。还引入 **long2short** 方法，将长 CoT 能力蒸馏到短 CoT 模型中。 |
| **K2**（2025 年 7 月） | 一个 **1T 总参 / 32B 激活的 MoE**。提出 **MuonClip 优化器**（Muon + 一种 "QK-clip" 技术）以应对训练不稳定；在 **15.5T tokens 上预训练，零 loss spike**。后训练包含大规模智能体数据合成流水线 + 联合 RL。在智能体/SWE 基准上表现强劲（65.8 SWE-Bench Verified）。 |
| **Kimi Linear**（2025 年 10 月） | 一个混合线性注意力架构，其核心是 **Kimi Delta Attention（KDA）**——用更细粒度的门控扩展 Gated DeltaNet。论文报告 KDA+MLA 混合在相同训练配方下*优于完整 MLA*，**KV 缓存减少 75%**，**1M 上下文下解码吞吐最高达 6×**。3B 激活 / 48B 总参。 |
| **K2.5**（2026 年 2 月） | 一个多模态智能体模型，强调**联合文本-视觉优化**（联合预训练、"zero-vision SFT"、联合文本-视觉 RL）。引入 **Agent Swarm**，一个自主的并行智能体编排框架；报告相对单智能体基线最高 4.5× 的延迟降低。 |
| **K3**（2026 年 7 月） | 一个 **2.8T 总参 / 104B 激活**的原生视觉 MoE，1M 上下文。基于 **KDA + Attention Residuals**，加上 **Stable LatentMoE**（896 个路由专家中激活 16 个）与 **SiTU-GLU**；报告相对 K2 **约 2.5× 的扩展效率**。后训练在通用/智能体/编码领域与多个推理努力等级上做 RL。基准主张：前沿水平，在其评测套件中仅落后 Claude Fable 5 与 GPT-5.6 Sol。 |
| **K3.1 Pro**（2026 年末） | 从 K3 出发，用**跨数百个下游领域的大规模联合 RL** 后训练；同样 2.8T/104B、1M 上下文。架构变化：**把 K3 的 24 个全注意力 Gated MLA 层替换为 24 个 Gated DSA 层**，以更低成本做长上下文；69 KDA + 24 Gated DSA。*（仅来自模型卡。）* |

## Kimi 谱系 / 演化路径

```
K1.5 (Jan 2025) ── RL scaling for reasoning (no MCTS/value/PRM), long2short
   │
   ├── K2 (Jul 2025) ── 1T MoE, MuonClip+QK-clip optimizer, agentic data synth + joint RL
   │      │
   │      └── K2.5 (Feb 2026) ── joint text-vision, Agent Swarm orchestration
   │
   ├── Kimi Linear (Oct 2025) ── KDA linear attention + MLA hybrid (efficiency track)
   │      │
   │      └── K3 (Jul 2026) ── 2.8T/104B，KDA + AttnRes + Stable LatentMoE，1M 上下文
   │             │
   │             └── K3.1 Pro (late 2026) ── Gated DSA 替换 Gated MLA；跨数百领域的联合 RL
```

三条路线如今汇合：**规模/智能体路线**（K2 → K2.5）、**效率/注意力路线**（Kimi Linear），以及它们在 **K3/K3.1 Pro** 中的**汇合**——KDA 来自效率路线，MLA（来自 DeepSeek）在 K3.1 中被稀疏 DSA 替换，规模/智能体数据与 RL 栈来自 K2/K2.5。这是本课程中"实验室把多条研究线合并进一个旗舰"最清晰的例子。

---

## Kimi K1.5 — 用于推理的 RL 扩展

> 来源：[2501.12599](https://arxiv.org/abs/2501.12599) 的摘要。

### 取得了什么（据摘要）

- 一个用 RL 训练的多模态 LLM，实现"在多个基准与模态上最先进的推理性能"，报告为 **AIME 77.5、MATH 500 96.2、Codeforces 第 94 百分位、MathVista 74.9**——据称与 OpenAI 的 o1 持平。
- 论文将其贡献定位为如下证据："扩展强化学习开启了人工智能持续改进的新轴线"，因为 RL 让 LLM 能够"通过学习以奖励进行探索来扩展其训练数据"（而预训练受限于可用的文本数据）。
- **long2short 方法**："使用长 CoT 技术来改进短 CoT 模型"，报告产生 SOTA 短 CoT 结果（60.8 AIME、94.6 MATH500、47.3 LiveCodeBench），"以巨大优势（最高 +550%）超越 GPT-4o 和 Claude Sonnet 3.5 等现有短 CoT 模型"。

### 工作原理（据摘要）

摘要明确说明了 K1.5 *不*使用什么以及使用什么：

- **所述关键要素**："长上下文扩展与改进的策略优化方法。"
- **明确不使用**："更复杂的技术，如蒙特卡洛树搜索、价值函数和过程奖励模型。"这与 DeepSeek-R1 的 GRPO（4.4 / 3.1）的极简 RL 哲学相同——避开早期推理 RL 工作的重型机制（AlphaCode 式 MCTS、过程奖励模型）。论文称之为"一个简化而有效的 RL 框架"。
- **long2short**：摘要描述了使用长 CoT 技术来改进短 CoT 模型——即把长推理模型的能力蒸馏回更快的短推理模型。（摘要未给出确切机制；这是摘要仅提供高层描述的唯一之处。）

### 在课程中的位置

K1.5 **与 DeepSeek-R1 同期**（均为 2025 年 1 月）并给出相同的概念要点：推理可以通过带有可验证奖励的 RL 来激发，*而无需* MCTS/价值函数/过程奖励模型。两篇论文独立地得出极简 RL 论题，这构成对该论题的有力证据。平行叙事见 [Reasoning (4.4)](../../04-training-and-alignment/04-reasoning/) 与 [DeepSeek-R1 (3.1)](../02-deepseek/)。

---

## Kimi K2 — MuonClip 优化器 + 智能体 MoE

> 来源：[2507.20534](https://arxiv.org/abs/2507.20534) 的摘要。

### 取得了什么（据摘要）

- 一个**具有 320 亿激活参数和 1 万亿总参数的混合专家 LLM**——即约 3% 激活，一个激进稀疏的 MoE。
- 在 **15.5 万亿 tokens 上预训练，"零 loss spike"**——摘要将训练稳定性作为标题性结果加以强调。
- "在开源非思考模型中达到最先进性能，在智能体能力上见长。"报告的数字：66.1 Tau2-Bench、76.5 ACEBench（En）、65.8 SWE-Bench Verified、47.3 SWE-Bench Multilingual、53.7 LiveCodeBench v6、49.5 AIME 2025、75.1 GPQA-Diamond、27.1 OJBench——"全部无需扩展思考"。
- 检查点（基座 + 后训练）已发布。

### 工作原理（据摘要）

两项具名技术贡献：

1. **MuonClip 优化器**。摘要称 K2"提出 MuonClip 优化器，它以新颖的 QK-clip 技术改进 Muon，在享受 Muon 先进 token 效率的同时应对训练不稳定"。即：MuonClip = Muon（一个在 LLM 训练中渐受青睐的近期优化器）**+ 一种 "QK-clip" 技术**，针对训练不稳定。"QK-clip"之名暗示它对注意力中 Q/K（查询/键）路径上的某些量进行截断或约束，以防注意力 logits 发散——这是大模型训练中一种已知的失效模式（注意力熵坍缩/爆炸）。摘要将 15.5T tokens 上的"零 loss spike"结果归功于这一组合。*（摘要未给出确切的截断规则；精确机制请参阅 PDF。）*
2. **后训练流水线**："一个多阶段后训练过程，以大规模智能体数据合成流水线和一个联合强化学习（RL）阶段为亮点，模型通过与真实和合成环境的交互来提升其能力。"因此 K2 的后训练是智能体数据合成 + 联合 RL——有别于纯基于偏好的对齐（DPO/RLHF，4.3），并面向工具使用/智能体能力。

### 架构对比（相对共识栈）

| 方面 | 共识（Qwen2.5/Llama-3） | **Kimi K2**（据摘要） |
|---|---|---|
| FFN | 稠密或 MoE | **1T 总参 / 32B 激活 MoE**（约 3% 激活——非常稀疏） |
| 优化器 | AdamW | **MuonClip（Muon + QK-clip）** |
| 训练稳定性声明 | （不一） | **15.5T tokens 上"零 loss spike"** |
| 后训练 | SFT + DPO/RLHF | **智能体数据合成 + 联合 RL** |
| 重点 | 通用/对话 | **智能体 / SWE** |

**优化器**是 K2 最具新意的、架构相邻的贡献——大多数实验室使用 AdamW，而用于前沿规模训练的 Muon 变体优化器是新兴的。QK-clip 思路（专门稳定注意力）联系到更宏大的主题：注意力 logit 不稳定是深度训练的一个关键失效模式。

### 在课程中的位置

K2 将 MoE 叙事（2.5）扩展到极端稀疏（3% 激活），并增加了一项优化器层面的创新。智能体数据合成 + 联合 RL 后训练是 2025 年的一个模式，亦见于 DeepSeek-V3.2（见下）与 GLM-4.5——"通过带环境交互的 RL 获得智能体能力"正取代"通过偏好 RL 实现指令遵循"成为后训练前沿。

---

## Kimi Linear — Kimi Delta Attention（KDA）

> 来源：[2510.26692](https://arxiv.org/abs/2510.26692) 的摘要。**这是架构上最具特色的 Kimi 论文。**

### 取得了什么（据摘要）

- 一个"混合线性注意力架构，首次在各种场景下的公平比较中超越完整注意力——包括短上下文、长上下文和强化学习（RL）扩展 regime"。"首次"/"公平比较"的措辞是论文的标题性主张：先前的线性注意力工作（2.6、3.5）以质量换效率；而 KDA 声称*并非如此*。
- 所述具体效率收益："将 KV 缓存用量降低最多 75%，并在 1M 上下文下实现最高 6 倍解码吞吐"，相对完整 MLA。
- 模型规模："3B 激活参数和 48B 总参数"，使用"KDA 与多头潜在注意力（Multi-Head Latent Attention，MLA）的逐层混合"。
- 已开源：KDA 内核、vLLM 实现、预训练 + 指令微调检查点。

### 工作原理（据摘要）

核心模块是 **Kimi Delta Attention（KDA）**，描述为：

> "一个富有表达力的线性注意力模块，它以更细粒度的门控机制扩展 Gated DeltaNet，从而更有效地利用有限的有限状态 RNN 记忆。"

因此 KDA 的谱系是：**DeltaNet → Gated DeltaNet → KDA**。DeltaNet 与 Gated DeltaNet 是近期的线性 RNN / 线性注意力变体（delta 规则家族——对固定大小循环状态的学习型、门控更新，概念上与 Mamba 的选择性 SSM 相邻，2.6）。KDA 相对 Gated DeltaNet 的贡献在于**"更细粒度的门控机制"**，使固定大小状态能存储更多有用信息（"更有效地利用有限的有限状态 RNN 记忆"）。

摘要还描述了一个面向硬件效率的**定制分块算法**，基于"对角加低秩（Diagonal-Plus-Low-Rank，DPLR）转移矩阵的一个特化变体，与一般 DPLR 形式相比大幅减少计算，同时与经典 delta 规则保持更一致"。这是内核层面的贡献：一种定制的并行扫描形式，使递推在大规模下可训练（类比于 FlashAttention 的分块如何使 softmax 注意力在大规模下可训练，2.4，以及 Mamba 的前缀扫描之于 SSM，2.6）。

**与 MLA 混合。**该架构是"KDA 与多头潜在注意力（MLA）的逐层混合"——即部分层使用 KDA（线性、固定状态），部分层使用 MLA（DeepSeek-V2 的低秩注意力，3.1）。这使 Kimi Linear 完全处于混合家族（2.6、3.4、3.5、3.6）之中：以线性层为主以获得 `O(T)` 计算和固定解码内存，配以 softmax 注意力层（此处为 MLA，而非原始 GQA）用于精确召回。

### 架构对比

| 方面 | 完整 MLA（DeepSeek，3.1） | **Kimi Linear（KDA + MLA 混合）** |
|---|---|---|
| 每层注意力 | 处处 MLA | **多数层用 KDA（线性）+ 部分层用 MLA** |
| 计算（线性层） | `O(T²)` | `O(T)` |
| KV 缓存 | 已经很小（MLA） | **比完整 MLA 小 75%** |
| 1M 上下文解码吞吐 | 基线 | **最高快 6×** |
| 相对完整注意力的质量 | （MLA ≈ MHA） | **摘要声称*优于*完整 MLA** |

### 在课程中的位置

Kimi Linear 是 **2025 年混合注意力浪潮的第三大条目**（继 MiniMax-01 的闪电注意力，3.5，与 NVIDIA 的 Nemotron-H Mamba 混合，3.4 之后），并且是首个在公平比较下*声称*质量*胜出*（而不仅是持平）完整注意力的。其 softmax 路径使用 MLA（而非原始注意力）值得注意——它在一个模型中结合了 2024–2025 年两大注意力效率思路（MLA 的低秩压缩，3.1，*以及*线性注意力的固定状态递推，2.6）。

---

## Kimi K2.5 — 多模态智能体 + Agent Swarm

> 来源：[2602.02276](https://arxiv.org/abs/2602.02276) 的摘要。

### 取得了什么（据摘要）

- 一个"开源多模态智能体模型"，"在包括编码、视觉、推理和智能体任务在内的各个领域取得最先进结果"。
- **Agent Swarm**："一个自主的并行智能体编排框架，能动态地将复杂任务分解为异构子问题并并发执行它们。"报告"相对单智能体基线最高 4.5× 的延迟降低"。
- 后训练检查点已发布。

### 工作原理（据摘要）

重点在于**联合文本-视觉优化**，以使"两种模态相互增强"，包含三项具名技术：

1. **联合文本-视觉预训练**，
2. **zero-vision SFT**（摘要未定义该术语；可能是一个在无先前视觉监督下初始化视觉能力的 SFT 阶段——但此为推断；摘要仅命名之），
3. **联合文本-视觉强化学习**。

这是**从零开始的原生多模态**哲学（参见 Gemini，3.2）向 RL 的延伸：不是把视觉编码器接到文本 LLM 上，而是在预训练*和* RL 中联合训练文本与视觉。Agent Swarm 贡献位于*推理/编排*层而非模型架构——这提醒我们"智能体智能"日益成为一种系统属性，而不仅是权重属性。

### 在课程中的位置

K2.5 将模块 3.7 与多模态（3.2 Gemini）和智能体 RL（DeepSeek-V3.2、GLM-4.5）主题相连接。在架构上它是 K2 的演进；独特贡献是联合模态训练与 Agent Swarm 编排。

---

---

## Kimi K3 — 2.8T MoE、KDA + Attention Residuals + Stable LatentMoE

> **来源。** [2607.24653](https://arxiv.org/abs/2607.24653) 的摘要与完整 PDF，撰写前已全文阅读
>（经 arXiv API 验证；v2，2026 年 7 月 27 日）。以下基准数字为**实验室自述**。

### 取得了什么（据摘要）

- 一个 **2.8T 参数 MoE，104B 激活参数**，原生视觉，**1M token 上下文**。
- 基于 **Kimi Delta Attention（KDA）**与 **Attention Residuals（AttnRes）**，"改善跨序列长度与模型深度的信息流"。
- **Stable LatentMoE**"每 token 有效激活 896 个路由专家中的 16 个"。
- 配合改进的数据/训练配方，相对 Kimi K2 获得**约 2.5× 的整体扩展效率**。
- 后训练为"跨通用、智能体、编码领域与多个推理努力等级的强化学习"，带来组合泛化与长程执行。
- 2.8T 规模下的基础设施：KDA 的算法–系统协同设计、带内存管理的完全均衡专家并行训练、**带持久 rollout 与 sandbox 状态的百万 token 智能体 RL**，以及部署创新。
- 评测主张：在编码、智能体、知识、推理、视觉上达到前沿水平；总体仍落后 **Claude Fable 5** 与 **GPT-5.6 Sol**，但稳定优于报告套件中的其他开源与专有模型。权重已发布。

### 架构（据 PDF）

主干为 **93 层（1 层稠密）**，hidden size **7,168**，**96 个注意力头**，词表 **160K**，**1M 训练上下文**。块模式为：

```
3 × (KDA → Stable LatentMoE) → 1 × (Gated MLA → Stable LatentMoE)
```

在主干中重复，并在末尾多加一个 Gated MLA 层，保证最后一层总是全局注意力。因此是 **69 个 KDA + 24 个 Gated MLA 层**。

四个组件承载架构论证：

1. **KDA（序列轴）。** KDA 在 delta-rule 递推上加入**逐通道遗忘门**。K3 把衰减参数化从 Kimi Linear 的无界负 Softplus 改为**有下界的缩放 sigmoid**：
   `g_t = g_min · Sigmoid(e^A z_t)`，`g_min = -5`，因此每个保留因子 `> e^-5`，16-token 累积衰减留在 BF16 范围内。实际收益：对角与非对角 tile 都能用稠密 Tensor Core 矩阵乘，去掉逐位置对的 diagonal 路径。K3 还使用**满秩、输入相关的输出门**与 `ShortConv + Swish + L2Norm` 投影。
2. **Gated MLA（全局轴）。** 周期性全局注意力层保留 DeepSeek 的 MLA 低秩 KV 缓存，但 K3 对所有 MLA 层使用 **NoPE**——不加显式位置编码，因为中间的 KDA 层提供位置敏感混合。这避免了扩展上下文时重调 RoPE base / YaRN。MLA 也加入满秩逐通道输出门，训练时注意力输出保持 **FP32** 以避免有偏舍入。
3. **Attention Residuals（深度轴）。** 不再只有单一残差流；每层用一个可学习**伪查询**对 embedding 与前序层输出做注意力加权。完整形式是 `O(L²d)`；K3 使用 **Block AttnRes**（8 个块 × 12 层，计入 embedding 共 9 个块），把内存/通信从 `O(Ld)` 降到 `O(Nd)`，同时保留大部分收益。
4. **Stable LatentMoE（宽度轴）。** 路由专家在 **3,584 维潜在空间**（模型宽度的一半）中运算，**2 个共享专家**保持全宽。三项改动让 16/896 路由稳定：**up-projection 前的 RMSNorm**、**SiTU-GLU**（对 GLU 两个分支都施加 `β·tanh(x/β)` 软上限；门分支 `β1=4`，up 分支 `β2=25`），以及 **Quantile Balancing**——用专家分数 margin 的 `1−k/n` 分位数设置路由偏置，并用直方图估计，使全局 batch 的分位数只需一次 all-reduce。

两个进一步细节：

- **Per-Head Muon。** K3 保留 Muon，但对每个注意力头的 Q/K/V 动量块分别做正交化，均衡各头更新尺度并略微降低优化器开销。
- **MoonViT-V2。** 一个 **27 层、约 0.4B** 的视觉 Transformer，**从零开始用下一 token 预测训练**，而非从 SigLIP 初始化。报告称从零训练的编码器梯度范数更低、尖峰更少，并在视觉评测上匹配 SigLIP 初始化基线。图像与视频共享参数；**2×2 pixel shuffle** 把视觉 token 削减 4×，支持 1M 上下文内最高 3584×3584 输入。

### 预训练与后训练

- **数据：** 四个文本域（网页、代码、数学、知识）加大规模视觉语料（caption、交错图文、OCR、视频、程序化视觉数据：SVG、3D、网页、游戏、CAD）。知识/数学语料用保真度校验的改写。
- **上下文课程：** 预训练 **8K → 64K**，cooldown 阶段 **256K → 1M**，把昂贵的长序列计算集中在总预算的一小部分。
- **缩放律：** K3 重新调 batch size、学习率、tokens-per-parameter 与模型形状；拟合曲线显示相对 K2 **约 2.5× 扩展效率**。报告还发现，在各自做超参搜索后，**cosine decay 优于 WSD**。
- **后训练：** SFT 冷启动 → 跨 **3 个领域 × 3 个推理努力等级 {low, high, max} = 9 个专家** 做 RL → **MOPD** 合并成一个模型。关键机制：按完成比例 `λ` 的 partial rollout 与可恢复 sandbox；用每题 token 预算（`τ·b0(x)`）控制努力；带 rubric 打分的 **Agentic Generative Reward Model**；以及从预训练 MTP 层微调的 EAGLE-3 式推测解码。
- **部署感知 QAT：** MoE 专家权重 **MXFP4**、激活 **MXFP8**，所有非专家组件保持更高精度；QAT 贯穿 SFT 与 RL，使 rollout 与训练共享同一量化方案。

### K3 在课程中的位置

K3 是 **Moonshot 多条研究线的汇合点**：

```
Kimi Linear 的 KDA（线性注意力）
        +
DeepSeek 的 MLA（K2/K2.5 已采用）
        +
K2/K2.5 的智能体数据 + RL 栈
        ↓
K3：2.8T 规模上的 KDA + AttnRes + Stable LatentMoE
```

它也是本课程中最大的、把**大部分层用线性注意力 + 周期性全局注意力**结合的开源模型——与 MiniMax-01/M4、Nemotron-H、Qwen4、Kimi Linear 相同的"以廉价层为主 + 周期性精确"模板。K3 的独特新增是 **AttnRes**（深度轴注意力）与 **Stable LatentMoE**（宽度轴稀疏 + 分位数均衡）。

---

## Kimi K3.1 Pro — Gated DSA + 跨数百领域的联合 RL

> **来源。** [Kimi K3.1 Pro 模型卡](https://huggingface.co/moonshotai/Kimi-K3.1-Pro)，已全文阅读。
> **模型卡未链接 K3.1 Pro 论文**；所有 K3.1 专属声明均为**实验室自述，未经论文验证**。以下基准
> 数字从模型卡表格转录，使用 `reasoning_effort="max"`。

### 它是什么（据模型卡）

- 一个**开放权重、原生多模态的智能体模型**，"我们迄今最强的 3T 级模型"。
- **从 Kimi K3 后训练**而来，使用**跨数百个下游领域的大规模联合强化学习**；K3.1 系列的首个模型。
- 同样 **2.8T 总参 / 104B 激活** MoE，**93 层（1 层稠密）**，**1,048,576 token 上下文**。
- 声称在"编码、3D 创作、金融研究、事实准确性及其他智能体能力"上有实质提升。

### 相对 K3 的架构变化

模型卡的脚注是关键改动：

> "与 Kimi K3 相比，我们把全注意力的 **Gated MLA** 层替换为 **Gated DeepSeek Sparse Attention（Gated DSA）** 层，以更高效地做长上下文建模。"

因此 K3.1 Pro 保留 K3 的 KDA 栈，但把 **24 个全局注意力层**从稠密 Gated MLA 换成**稀疏 Gated DSA**：

| 方面 | **Kimi K3** | **Kimi K3.1 Pro** |
|---|---|---|
| 总参 / 激活 | 2.8T / 104B | **2.8T / 104B** |
| 层数 | 93（1 层稠密） | **93（1 层稠密）** |
| 注意力组成 | **69 KDA + 24 Gated MLA** | **69 KDA + 24 Gated DSA** |
| 全局注意力 | 稠密 MLA、NoPE、满秩门 | **Gated DSA**（稀疏选择） |
| DSA 索引器 | — | **32 头、头维 128、Top-K 2048** |
| MoE | Stable LatentMoE，896 专家，16 激活 + 2 共享 | 相同（latent 3584、expert 3072） |
| 激活函数 | SiTU-GLU | **SiTU-GLU** |
| 视觉 | MoonViT-V2 | **MoonViT-V2（401M）** |
| 量化 | MXFP4 权重 / MXFP8 激活 QAT | 相同 |
| 上下文 | 1M | **1M** |
| 推理控制 | low / high / max | **low / high / max（默认 max）** |

这是一次直接的**跨实验室采纳**：Moonshot 用自己的稠密全局注意力层换成 DeepSeek 的稀疏注意力（DSA），与 GLM-5 从 DeepSeek-V3.2 采纳 DSA 是同一方向。2026 的模式已很明确——**稀疏全局注意力正在成为混合栈中的默认周期层**。

### 部分基准结果（据模型卡，max 努力）

模型卡把 K3.1 Pro 与 Claude Fable 5.1、GPT-6 Astra、Claude Opus 5.5、DeepSeek-V4.1-Flash-1017、GLM-5.3 对比。部分行：

| 基准 | K3.1 Pro | 表中最佳对比 |
|---|---:|---:|
| Terminal-Bench 4.0 | **65.7** | Opus 5.5 66.4；Fable 5.1 57.9；GPT-6 Astra 58.2 |
| SWE Marathon v1.1 | **51.7** | Opus 5.5 46.3；Fable 5.1 45.6；GPT-6 Astra 42.5 |
| DeepSWE v1.1 | **75.5** | DeepSeek-V4.1 77.0；Opus 5.5 74.2；GPT-6 Astra 74.1 |
| HLE-Full w/ tools | **70.0** | Opus 5.5 67.7；Fable 5.1 65.6；GPT-6 Astra 57.2 |
| BrowseComp | **92.1** | GPT-6 Astra 91.5；Opus 5.5 90.8 |
| BenchCAD w/o tools | **72.8** | Opus 5.5 73.0；Fable 5.1 60.6 |
| MMMU-Pro w/ python | **90.0** | Opus 5.5 89.8；Fable 5.1 88.4 |

**请谨慎解读。** 模型卡脚注说明，各行使用的 harness、来源与 judge 模型不同（有些来自官方榜单，有些来自发布博客，有些是在 H20 而非 H100 上的内部评测）。这是厂商对比表，不是受控的第三方基准。

### 在课程中的位置

K3.1 Pro 是 K3"架构重"发布之后的**后训练重**对应物：

- **架构：** K3 在 2.8T 规模引入 KDA + AttnRes + Stable LatentMoE。
- **K3.1 Pro：** 保留该主干，把 Gated MLA → **Gated DSA**，并把发布重点放在**跨数百领域的联合 RL**及智能体/编码/3D/金融提升上。
- **推理控制：** `low` / `high` / `max`（默认 `max`），与 MiniMax-M4（五级）、Qwen4（四级）、DeepSeek（可控推理努力）是同一模式。

K3 → K3.1 Pro 这一对，清晰地展示了 2026 年**架构扩展**（新注意力/内存机制）与**后训练扩展**（跨多领域、多努力等级的 RL）的分工，而二者共享同一基座权重家族。

## Moonshot / Kimi 对本课程为何重要

- **K1.5** 是极简 RL（无 MCTS/价值/PRM）能激发推理的*第二个*独立存在证明（与 DeepSeek-R1 并列）——强化了 4.4 的论题。
- **K2 的 MuonClip / QK-clip** 是一项真正新颖的*优化器层面*贡献（多数架构创新在层级；这在训练算法层面），并直接针对注意力不稳定这一失效模式。
- **Kimi Linear 的 KDA** 是混合注意力路线迄今最强的主张——*优于*完整注意力，而非仅仅以更低成本持平。它还独特地将 KDA（线性）*与 MLA*（DeepSeek 的低秩 softmax 注意力）结合，桥接了两种效率思路。
- Kimi 谱系展现了 2025 年的分叉：一条**规模+智能体路线**（K2→K2.5）和一条**效率+注意力路线**（Kimi Linear），二者均源自 K1.5 的推理基础——随后在 **K3/K3.1 Pro** 中**汇合**。
- **K3 是本课程中首个开放 2.8T 级模型**，它引入两个不只是注意力微调的新想法：**Attention Residuals**（对前序层输出做注意力，而非单一残差流）与 **Stable LatentMoE**（潜在路由专家 + SiTU-GLU + 分位数均衡，16/896 稀疏）。
- **K3.1 Pro 是一个清晰的跨实验室采纳案例**：Moonshot 用自己的稠密 Gated MLA 全局层换成 **DeepSeek 的 Gated DSA**，与 GLM-5 选择的方向相同。两家独立实验室在 2026 年采纳 DeepSeek 稀疏注意力，是它正成为混合栈默认周期层的有力证据。

## 复现 / 验证说明

- 五篇论文均**在 arXiv 上开放获取**，发布的模型提供**开放权重**（K2 基座+后训练、Kimi Linear 检查点、K2.5 后训练、K3 完整权重）。K3.1 Pro 模型卡称其是在 `kimi-k3.1-pro` 许可下的**开放权重**模型；商用前请核对许可条款。
- **K3** 有论文依据：架构与约 2.5× 扩展效率来自技术报告。该效率是拟合缩放律的结果，并非独立复现。基准对比（落后 Fable 5 / GPT-5.6 Sol、优于其余）是实验室在自建套件上的自述。
- **K3.1 Pro 仅来自模型卡。** 其架构表是明确的，但基准表混合了官方榜单、发布博客与不同硬件上的内部运行（模型卡脚注自己说明了）。请把跨模型排名视为厂商自述，而非受控结果。
- Kimi Linear"在公平比较下超越完整注意力"的主张最强、最值得审视——请在自己的工作负载上验证，因为"公平比较"的定义各异。75% KV 缓存与 6× 吞吐的主张是机制性的，更可直接验证。
- K2 的"零 loss spike"是训练动力学声明；没有完整运行则不可独立复现，但已发布的基座检查点与稳定训练一致。

## 本仓库中的相关内容

- 平行的推理 RL 叙事：[DeepSeek-R1 (3.1)](../02-deepseek/)、[Reasoning (4.4)](../../04-training-and-alignment/04-reasoning/)。
- KDA 所加入的混合注意力家族：[Mamba (2.6)](../../02-architecture-innovations/06-alternative-architectures/)、[MiniMax-01 (3.5)](../05-minimax/)、[Nemotron-H (3.4)](../03-nvidia/)。
- MLA（Kimi Linear 与之混合）：[DeepSeek-V2 (3.1)](../02-deepseek/)。
- MoE + 智能体 RL 后训练模式：[DeepSeek-V3.2 (3.1)](../02-deepseek/)、[GLM-4.5 (3.6)](../06-glm/)。
