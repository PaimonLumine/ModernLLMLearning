# Moonshot / Kimi — K1.5, K2, Kimi Linear, K2.5

> **模块 3.7** · Moonshot AI 的 Kimi 家族。应覆盖该实验室的请求而加入课程。**下文每一项主张均以论文摘要为来源（撰写前已全文阅读；引用为行内形式）。**Kimi 谱系以三项独特贡献著称：(1) **用于推理的 RL 扩展**（K1.5，与 DeepSeek-R1 同期），(2) 用于稳定大型 MoE 训练的 **MuonClip 优化器与 QK-clip**（K2），以及 (3) **Kimi Delta Attention（KDA）**，一个新的线性注意力模块，论文报告其在公平比较下*优于完整注意力*（Kimi Linear）。

**论文（本地位于 `./papers/`）：**
- Kimi Team — *Kimi k1.5: Scaling Reinforcement Learning with LLMs*, 2025。ArXiv
  [2501.12599](https://arxiv.org/abs/2501.12599)
- Kimi Team — *Kimi K2: Open Agentic Intelligence*, 2025。ArXiv
  [2507.20534](https://arxiv.org/abs/2507.20534)
- Kimi Team — *Kimi Linear: An Expressive, Efficient Attention Architecture*, 2025。ArXiv
  [2510.26692](https://arxiv.org/abs/2510.26692)
- Kimi Team — *Kimi K2.5: Visual Agentic Intelligence*, 2026。ArXiv
  [2602.02276](https://arxiv.org/abs/2602.02276)

> **来源说明。**下文的解释派生自这四篇论文的逐字摘要（经 arXiv API 获取）。在摘要对某细节保持沉默之处，本模块明确说明而非推断。关于完整架构细节（层数、确切超参数），请参阅已下载的 PDF。

---

## TL;DR（来自摘要）

| 论文 | 要点（作者自述） |
|---|---|
| **K1.5**（2025 年 1 月） | 一个用于推理的 RL 训练多模态 LLM；"长上下文扩展与改进的策略优化方法是关键要素"；明确*不*依赖 MCTS、价值函数或过程奖励模型。报告与 OpenAI o1 持平（如 77.5 AIME、96.2 MATH-500）。还引入 **long2short** 方法，将长 CoT 能力蒸馏到短 CoT 模型中。 |
| **K2**（2025 年 7 月） | 一个 **1T 总参 / 32B 激活的 MoE**。提出 **MuonClip 优化器**（Muon + 一种 "QK-clip" 技术）以应对训练不稳定；在 **15.5T tokens 上预训练，零 loss spike**。后训练包含大规模智能体数据合成流水线 + 联合 RL。在智能体/SWE 基准上表现强劲（65.8 SWE-Bench Verified）。 |
| **Kimi Linear**（2025 年 10 月） | 一个混合线性注意力架构，其核心是 **Kimi Delta Attention（KDA）**——用更细粒度的门控扩展 Gated DeltaNet。论文报告 KDA+MLA 混合在相同训练配方下*优于完整 MLA*，**KV 缓存减少 75%**，**1M 上下文下解码吞吐最高达 6×**。3B 激活 / 48B 总参。 |
| **K2.5**（2026 年 2 月） | 一个多模态智能体模型，强调**联合文本-视觉优化**（联合预训练、"zero-vision SFT"、联合文本-视觉 RL）。引入 **Agent Swarm**，一个自主的并行智能体编排框架；报告相对单智能体基线最高 4.5× 的延迟降低。 |

## Kimi 谱系 / 演化路径

```
K1.5 (Jan 2025) ── RL scaling for reasoning (no MCTS/value/PRM), long2short
   │
   ├── K2 (Jul 2025) ── 1T MoE, MuonClip+QK-clip optimizer, agentic data synth + joint RL
   │      │
   │      └── K2.5 (Feb 2026) ── joint text-vision, Agent Swarm orchestration
   │
   └── Kimi Linear (Oct 2025) ── KDA linear attention + MLA hybrid (efficiency track)
```

两条路线从 K1.5 的推理基础分叉：一条**规模/智能体路线**（K2 → K2.5）和一条**效率/注意力路线**（Kimi Linear）。注意力路线在架构上最具特色，并直接关联到模块 2.6、3.4、3.5 的混合注意力主题。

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

## Moonshot / Kimi 对本课程为何重要

- **K1.5** 是极简 RL（无 MCTS/价值/PRM）能激发推理的*第二个*独立存在证明（与 DeepSeek-R1 并列）——强化了 4.4 的论题。
- **K2 的 MuonClip / QK-clip** 是一项真正新颖的*优化器层面*贡献（多数架构创新在层级；这在训练算法层面），并直接针对注意力不稳定这一失效模式。
- **Kimi Linear 的 KDA** 是混合注意力路线迄今最强的主张——*优于*完整注意力，而非仅仅以更低成本持平。它还独特地将 KDA（线性）*与 MLA*（DeepSeek 的低秩 softmax 注意力）结合，桥接了两种效率思路。
- Kimi 谱系展现了 2025 年的分叉：一条**规模+智能体路线**（K2→K2.5）和一条**效率+注意力路线**（Kimi Linear），二者均源自 K1.5 的推理基础。

## 复现 / 验证说明

- 全部四篇论文**在 arXiv 上开放获取**，其中三篇提供**开放权重**（K2 基座+后训练、Kimi Linear 检查点、K2.5 后训练）。能力可验证。
- Kimi Linear"在公平比较下超越完整注意力"的主张最强、最值得审视——请在自己的工作负载上验证，因为"公平比较"的定义各异。75% KV 缓存与 6× 吞吐的主张是机制性的，更可直接验证。
- K2 的"零 loss spike"是训练动力学声明；没有完整运行则不可独立复现，但已发布的基座检查点与稳定训练一致。

## 本仓库中的相关内容

- 平行的推理 RL 叙事：[DeepSeek-R1 (3.1)](../02-deepseek/)、[Reasoning (4.4)](../../04-training-and-alignment/04-reasoning/)。
- KDA 所加入的混合注意力家族：[Mamba (2.6)](../../02-architecture-innovations/06-alternative-architectures/)、[MiniMax-01 (3.5)](../05-minimax/)、[Nemotron-H (3.4)](../03-nvidia/)。
- MLA（Kimi Linear 与之混合）：[DeepSeek-V2 (3.1)](../02-deepseek/)。
- MoE + 智能体 RL 后训练模式：[DeepSeek-V3.2 (3.1)](../02-deepseek/)、[GLM-4.5 (3.6)](../06-glm/)。
