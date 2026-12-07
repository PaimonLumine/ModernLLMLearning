# 学习路线图 — 一条按依赖顺序贯穿现代 LLM 的路径

本路线图对课程中的每一篇论文进行排序，确保**每个概念都只在其所依赖的概念之后才讲授**。把它当作一张有向图来读：如果遇到不认识的术语，就跳转到它的来源模块（已链接），然后再回来。

四个阶段大致为：**(1) 学习基础底座 → (2) 学习现代模型替换进来的组件 → (3) 看各家实验室如何把它们组装起来 → (4) 学习这套组装如何被训练与对齐。** 还有一个**阶段 5（推理与服务）**：模型在被服务化之前只是一堆权重。

`⭐` 标记不可或缺的核心；其余皆为可按需取样的拓展深度。

---

## 阶段 1 — 基础（每篇论文都默认你已掌握的底座）

| # | 模块 | 论文 | ArXiv | 为何在此 |
|---|---|---|---|---|
| 1.0 ⭐ | [Transformer 解剖](../01-foundations/02-transformer-anatomy/) | *（我们的讲解）* | — | 参考架构。我们在此定义*编码器/解码器块、残差流、注意力头、KV 缓存、前置/后置 LN（pre/post-LN）*，以便后续模块只需说"常规 Transformer 块"就能精确指代。 |
| 1.1 ⭐ | [Attention Is All You Need](../01-foundations/01-attention-is-all-you-need/) | Vaswani et al. 2017 | [1706.03762](https://arxiv.org/abs/1706.03762) | 起点。缩放点积注意力（scaled dot-product attention）、多头注意力（multi-head attention）、正弦位置编码（sinusoidal PE）、编码器–解码器 Transformer。 |
| 1.2 | [BERT](../01-foundations/03-bert/) | Devlin et al. 2018 | [1810.04805](https://arxiv.org/abs/1810.04805) | 确立了**仅编码器 / 双向 / MLM** 这一分支，以及预训练再微调的范式。 |
| 1.3 ⭐ | [GPT 家族](../01-foundations/04-gpt-family/) | Radford 2018/19；Brown et al. 2020 | [1801.1017](https://arxiv.org/abs/1801.1017), [2005.14165](https://arxiv.org/abs/2005.14165) | 确立了**仅解码器 / 自回归 / 下一 token** 这一分支，*每一*现代 LLM 皆由此衍生。GPT-3 引入了上下文学习（in-context learning）与少样本提示（few-shot prompting）。 |
| 1.4 | [T5](../01-foundations/05-t5/) | Raffel et al. 2019 | [1910.10683](https://arxiv.org/abs/1910.10683) | **编码器–解码器 / 文本到文本（text-to-text）** 这一框架——对于理解某些 MoE 设计以及 Google 的技术脉络仍然重要。 |

> **阶段 1 后的检查点：** 你应能凭记忆画出一个仅解码器 Transformer 块，并解释*为何自回归解码需要 KV 缓存*。

---

## 阶段 2 — 架构创新（组件菜单）

这些是构建模块。现代旗舰模型最好理解为**一个仅解码器 Transformer，其每个默认组件都被替换成了下面这些之一**。各模块按先决条件在前的顺序排列。

| # | 模块 | 论文 | ArXiv | 先修 |
|---|---|---|---|---|
| 2.1 ⭐ | [归一化](../02-architecture-innovations/02-normalization/) | LayerNorm (Ba 2016)；Pre-LN (Xiong 2020)；RMSNorm (Zhang 2019)；DeepNorm (Wang 2022) | [1607.06450](https://arxiv.org/abs/1607.06450), [2002.04745](https://arxiv.org/abs/2002.04745), [1910.07467](https://arxiv.org/abs/1910.07467), [2203.00555](https://arxiv.org/abs/2203.00555) | 1.0 |
| 2.2 ⭐ | [激活函数](../02-architecture-innovations/04-activation-functions/) | GLU Variants (Shazeer 2020) | [2002.05202](https://arxiv.org/abs/2002.05202) | 1.0 |
| 2.3 ⭐ | [位置编码](../02-architecture-innovations/01-positional-encoding/) | RoPE (Su et al. 2021)；ALiBi (Press et al. 2021) | [2104.09864](https://arxiv.org/abs/2104.09864), [2108.12409](https://arxiv.org/abs/2108.12409) | 1.1 |
| 2.4 ⭐ | [注意力效率](../02-architecture-innovations/03-attention-efficiency/) | FlashAttention (Dao 2022)；FlashAttention-2 (2023)；MQA (Shazeer 2019)；GQA (Ainslie 2023) | [2205.14135](https://arxiv.org/abs/2205.14135), [2307.08691](https://arxiv.org/abs/2307.08691), [1911.02150](https://arxiv.org/abs/1911.02150), [2305.13245](https://arxiv.org/abs/2305.13245) | 1.1 |
| 2.5 ⭐ | [混合专家（Mixture of Experts）](../02-architecture-innovations/05-mixture-of-experts/) | Sparse MoE (Shazeer 2017)；GShard (2020)；Switch Transformer (2021) | [1701.06538](https://arxiv.org/abs/1701.06538), [2006.16668](https://arxiv.org/abs/2006.16668), [2101.03961](https://arxiv.org/abs/2101.03961) | 1.0, 2.1 |
| 2.6 | [替代架构](../02-architecture-innovations/06-alternative-architectures/) | Mamba (Gu & Dao 2023)；线性注意力 | [2312.00752](https://arxiv.org/abs/2312.00752) | 1.1, 2.4 |

> **阶段 2 后的检查点：** 给定一张 2025 年的模型卡片，上面写着"decoder-only、RMSNorm、SwiGLU、RoPE、GQA、分组查询 + 共享专家 MoE、MTP 头"，你应确切知道每个术语来自哪个模块，以及它能带来什么。

---

## 阶段 3 — 各实验室架构（组装）

现在我们来看各家实验室如何把阶段 2 的组件*组装*成一个旗舰模型。按此顺序阅读各实验室：先看 DeepSeek（它引入了 2024 年被模仿最多的技巧——MLA），再看其余。

| # | 模块 | 代表论文 | ArXiv | 需掌握的关键创新 |
|---|---|---|---|---|
| 3.1 ⭐ | [DeepSeek](../03-lab-architectures/02-deepseek/) | V2 (2024), V3 (2024), R1 (2025), V3.2 (2025), V4 (2026), V4.1-Flash (2026) | [2405.04434](https://arxiv.org/abs/2405.04434), [2412.19437](https://arxiv.org/abs/2412.19437), [2501.12948](https://arxiv.org/abs/2501.12948), [2512.02556](https://arxiv.org/abs/2512.02556), [2606.19348](https://arxiv.org/abs/2606.19348), [2609.19969](https://arxiv.org/abs/2609.19969) | **MLA**（低秩 KV 压缩）——自 GQA 以来最大的注意力重设计；无辅助损失（auxiliary-loss-free）的 MoE 负载均衡；**多 token 预测（MTP）**；用于推理强化学习（RL）的 GRPO；**DSA**（稀疏注意力，V3.2）+ 将 RL 规模化到 GPT-5 水平；**V4** 混合 CSA+HCA 注意力 + mHC + Muon 优化器，在仅为 V3.2 KV 缓存 10% 的开销下支持 1M 上下文；**V4.1-Flash** CED（预填充 8B / 解码 16B）+ CSA2 跨层复用 + FP4 KV + SWA Bounded Replay，全局 KV 890 B/token。 |
| 3.2 ⭐ | [Google](../03-lab-architectures/01-google/) | PaLM (2022)；Chinchilla (2022)；Gemini (2023) | [2204.02311](https://arxiv.org/abs/2204.02311), [2203.15556](https://arxiv.org/abs/2203.15556), [2312.11805](https://arxiv.org/abs/2312.11805) | Chinchilla 缩放定律（计算最优训练）；PaLM 在 FFN 中的并行计算；Gemini 的原生多模态与长上下文。 |
| 3.3 | [Qwen](../03-lab-architectures/04-qwen/) | Qwen, Qwen2, Qwen2.5, Qwen3, Qwen4 | [2309.16609](https://arxiv.org/abs/2309.16609), [2407.10671](https://arxiv.org/abs/2407.10671), [2505.09388](https://arxiv.org/abs/2505.09388) | 简洁的仅解码器配方；稠密 + MoE 变体；SwiGLU+RMSNorm+RoPE+GQA 组合；经 YaRN 实现长上下文；**Qwen3 的统一思考/非思考模式 + 思考预算**；**Qwen4** 混合 Gated DeltaNet（线性）+ Qwen Sparse Attention、256 专家 MoE、20B n-gram embedding、3B 激活下原生 1M 上下文。*（Qwen4 仅来自模型卡，未经论文验证。）* |
| 3.4 | [NVIDIA](../03-lab-architectures/03-nvidia/) | Nemotron-4 340B (2024)；Nemotron-H (2025)；Llama-Nemotron (2025)；NV-Embed (2024) | [2406.11704](https://arxiv.org/abs/2406.11704), [2504.03624](https://arxiv.org/abs/2504.03624), [2505.00949](https://arxiv.org/abs/2505.00949), [2405.17428](https://arxiv.org/abs/2405.17428) | 系统级数据构建（SFT/奖励模型/AI 反馈）；**Nemotron-H** Mamba-Transformer 混合 + 深度上扩展（depth-up-scaling）；高效推理蒸馏。 |
| 3.5 ⭐ | [MiniMax](../03-lab-architectures/05-minimax/) | MiniMax-01 (2025), MiniMax-M3 (2026), MiniMax-M4 (2026) | [2501.08313](https://arxiv.org/abs/2501.08313), [2606.13392](https://arxiv.org/abs/2606.13392), *（M4：仅 PDF）* | **MiniMax-01**：Lightning Attention（线性注意力）混合——首个生产级线性注意力 LLM。**MiniMax-M3**：转向 **MSA**（MiniMax Sparse Attention，MiniMax 稀疏注意力）——分块稀疏 softmax，由索引分支为每个 GQA 组选择 top-k KV 块；在 1M 上下文下计算量降低 28.4×。**MiniMax-M4**：MSA2（共享 KV MQA、16-token 块、压缩索引器、前瞻）+ MFlashKV SSD 卸载 + 28 专家 RL → MOPD，2.74T/66B 激活。*（技术报告 PDF，无 arXiv ID。）* |
| 3.6 | [GLM](../03-lab-architectures/06-glm/) | ChatGLM, GLM-4, GLM-4.5, GLM-5 | [2406.12793](https://arxiv.org/abs/2406.12793), [2508.06471](https://arxiv.org/abs/2508.06471), [2602.15763](https://arxiv.org/abs/2602.15763) | 自回归填空（blank-filling）目标；GLM-4.5 的 MoE + 混合推理（思考/直接）+ RL 后训练——ARC 收敛。**GLM-5 采用 DSA**（来自 DeepSeek-V3.2）+ 异步 RL 基础设施 + 智能体 RL 算法。*（截至 2026 年 6 月，arXiv 上不存在 GLM-5.2 论文——见模块 3.6。）* |
| 3.7 ⭐ | [Moonshot / Kimi](../03-lab-architectures/07-moonshot/) | Kimi K1.5, K2, Kimi Linear, K2.5, K3, K3.1 Pro | [2501.12599](https://arxiv.org/abs/2501.12599), [2507.20534](https://arxiv.org/abs/2507.20534), [2510.26692](https://arxiv.org/abs/2510.26692), [2602.02276](https://arxiv.org/abs/2602.02276), [2607.24653](https://arxiv.org/abs/2607.24653) | **K1.5** 用于推理的极简 RL（与 R1 同期）；**K2** MuonClip/QK-clip 优化器 + 智能体 RL；**Kimi Linear** KDA 线性注意力（声称*超越*全注意力）与 MLA 混合；**K2.5** 文本-视觉联合 + Agent Swarm；**K3** 2.8T/104B，KDA + **Attention Residuals** + **Stable LatentMoE**（16/896 专家），相对 K2 约 2.5× 扩展效率；**K3.1 Pro** 用 **Gated DSA** 替换 Gated MLA，并加入跨数百领域的联合 RL。*（K3.1 Pro 仅来自模型卡。）* |

> **本次修订新增：** DeepSeek-V4.1-Flash（★CED + CSA2 + FP4 KV + SWA Bounded Replay）、Qwen4（★混合 Gated DeltaNet + Qwen Sparse Attention + n-gram embedding；*仅来自模型卡*）、MiniMax-M4（★MSA2 + MFlashKV + 28 专家 RL → MOPD；*技术报告 PDF*）、Kimi K3/K3.1 Pro（★KDA + AttnRes + Stable LatentMoE；★Gated DSA；K3.1 Pro *仅来自模型卡*）章节。此前的修订已加入 Moonshot/Kimi（3.7）、DeepSeek-V3.2（★DSA）、Qwen3（★统一思考模式）和 GLM-4.5（★混合推理）。跨实验室谱系图（标注了各项创新）见 [`lab-evolution-paths.zh.md`](./lab-evolution-paths.zh.md)，交互式知识图谱见 [`../assets/interactive-graph.html`](../assets/interactive-graph.html)。
>
> **阶段 3 后的检查点：** 你应能填满一张覆盖全部七家实验室的对比表（架构、注意力、位置编码、归一化、激活、MoE 策略、上下文长度、训练目标、推理模式），并识别出这些收敛趋势：**混合注意力**（MiniMax/NVIDIA/Kimi/GLM）、**统一思考模式**（Qwen/NVIDIA/GLM）、**智能体 RL 后训练**（DeepSeek-V3.2/Kimi/GLM）、**MoE 旗舰**（全部）。

---

## 阶段 4 — 训练与对齐（组装如何完成）

| # | 模块 | 论文 | ArXiv | 先修 |
|---|---|---|---|---|
| 4.1 ⭐ | [缩放定律](../04-training-and-alignment/01-scaling-laws/) | Kaplan (2020)；Chinchilla (2022) | [2001.08361](https://arxiv.org/abs/2001.08361), [2203.15556](https://arxiv.org/abs/2203.15556) | 1.3 |
| 4.2 | [预训练](../04-training-and-alignment/02-pretraining/) | 分词（BPE/SentencePiece）、数据混合、课程、MTP | 多篇 | 4.1 |
| 4.3 ⭐ | [对齐](../04-training-and-alignment/03-alignment/) | InstructGPT/RLHF (2022)；Constitutional AI (2022)；DPO (2023)；RLAIF | [2203.02155](https://arxiv.org/abs/2203.02155), [2212.08073](https://arxiv.org/abs/2212.08073), [2305.18290](https://arxiv.org/abs/2305.18290) | 1.3 |
| 4.4 ⭐ | [推理](../04-training-and-alignment/04-reasoning/) | Chain-of-Thought (2022)；Self-Consistency；DeepSeek-R1 (2025) | [2201.11903](https://arxiv.org/abs/2201.11903), [2501.12948](https://arxiv.org/abs/2501.12948) | 4.3, 3.1 |

> **阶段 4 后的检查点：** 解释为何 Chinchilla 的"每参数 20 个 token"法则到 2024 年被*放弃*，DPO 在 RLHF 中取代了什么，以及 R1 如何在*没有*人工标注 CoT 语料的情况下把一个基座模型变成推理器。

---

## 阶段 5 — 推理与服务（模型如何成为服务）

阶段 1–4 构建的模型在被服务化之前只是一堆权重。本阶段涵盖将它们转化为高吞吐、低延迟服务的那套服务栈。阶段 2 减小 KV 缓存的*体积*（GQA、MLA、MSA）；阶段 5 降低*使用它的成本*。

| # | 模块 | 论文 | ArXiv | 所攻克的瓶颈 |
|---|---|---|---|---|
| 5.1 ⭐ | [vLLM / PagedAttention](../05-inference-and-serving/01-vllm-pagedattention/) | Kwon et al. 2023 | [2309.06180](https://arxiv.org/abs/2309.06180) | KV 缓存内存浪费（碎片化）→ 借鉴操作系统分页的类比，2–4× 吞吐 |
| 5.2 ⭐ | [SGLang / RadixAttention](../05-inference-and-serving/02-sglang-radixattention/) | Zheng et al. 2023 | [2312.07104](https://arxiv.org/abs/2312.07104) | 冗余前缀重计算 → 将 KV 缓存作为共享基数树，最高 6.4× 吞吐 |
| 5.3 | [调度：分块预填充与解耦](../05-inference-and-serving/03-scheduling-chunked-prefill/) | SARATHI (Agrawal 2023), DistServe (Zhong 2024) | [2308.16369](https://arxiv.org/abs/2308.16369), [2401.09670](https://arxiv.org/abs/2401.09670) | 计算利用率不足（解码受内存带宽限制）→ 将解码搭便车于预填充之上，或对各阶段进行解耦 |
| 5.4 | [投机解码](../05-inference-and-serving/04-speculative-decoding/) | Medusa (Cai 2024), EAGLE (Li 2024), DSpark (Cheng 2026) | [2401.10774](https://arxiv.org/abs/2401.10774), [2401.15077](https://arxiv.org/abs/2401.15077), *(仅 PDF)* | 顺序延迟（每趟 1 个 token）→ 预测 k 个 token，一趟内完成验证，2.2–3.6× 加速。**DSpark**（2026）：半自回归起草器（并行主干 + 轻量序列头）+ 基于置信度调度、感知负载的验证；在 DeepSeek-V4 生产环境中带来 60–85% 的单用户加速 |
| 5.5 | [面向服务的注意力内核](../05-inference-and-serving/05-attention-kernels/) | FlashInfer (Ye 2025) | [2501.01005](https://arxiv.org/abs/2501.01005) | 内核无法处理分页/稀疏/动态 KV → JIT 编译的可组合块稀疏内核 |

> **阶段 5 后的检查点：** 解释四大服务瓶颈（内存浪费、计算利用率不足、冗余计算、顺序延迟）以及各自对应哪种技术来解决；描述 vLLM 和 SGLang 如何将 PagedAttention + 调度 + RadixAttention + FlashInfer 组合成一套服务栈；并将 MTP（3.1）与投机解码（5.4）联系起来，作为架构→服务的纽带——包括 **DSpark**（2026）如何把 MTP 这个训练期理念转化为生产服务层（DeepSeek-V4 起草器），并配以感知负载、无损的验证。

### 各框架（各自组合了哪些技术）

| 框架 | 关键技术 |
|---|---|
| **vLLM** | PagedAttention + 连续批处理（continuous batching）+ 分块预填充（chunked prefill）+ FlashAttention/FlashInfer |
| **SGLang** | RadixAttention + 前端 DSL + 分块预填充 + FlashInfer |
| **TensorRT-LLM** (NVIDIA) | 融合内核 + 在途批处理（in-flight batching）+ FP8/INT4 量化（无单一论文） |
| **TGI** (HuggingFace) | 连续批处理 + FlashAttention |

---

## 建议的 4 周进度

| 周 | 模块 | 产出 |
|---|---|---|
| 1 | 1.0–1.3, 2.1–2.2 | 能画出并标注一个现代 Transformer 块 |
| 2 | 2.3–2.6 | 能论证每一次默认组件替换（RoPE/RMSNorm/SwiGLU/GQA/MoE） |
| 3 | 3.1–3.6 | 能凭记忆填满六家实验室对比表 |
| 4 | 4.1–4.4 | 能端到端描述完整的 训练→对齐→推理 流水线 |

## 术语表与索引

跨模块术语（MLA、MTP、GRPO、YaRN、MQA/GQA 等）在首次出现处就地定义，并汇总于 [`assets/glossary.zh.md`](../assets/glossary.zh.md)。图示汇总于 [`assets/svg/`](../assets/svg/)。
