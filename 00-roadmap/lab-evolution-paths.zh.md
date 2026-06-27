# 各实验室演进路径与创新图谱

> [`lab-lineage.svg`](../assets/svg/lab-lineage.svg) 的配套文档。本文档追溯各家实验室的模型谱系（哪个模型衍生自哪个），标注每家引入的**主打创新 ★**，并——最重要的——绘出**跨实验室采纳箭头**：哪些理念从一家实验室传播到其他实验室。后者才是 2024–2026 的真正主线。

在浏览器中打开该 SVG 以查看可视化图谱；本文档是带注释的图例。

![谱系图](../assets/svg/lab-lineage.svg)

---

## 各实验室演进路径（标注创新 ★）

### Google
```
Transformer (2017, ★缩放点积 + 多头注意力)
  → T5 (2019, span-corruption 文本到文本) / BERT 谱系 (2018, ★MLM)
  → PaLM (2022, ★并行 FFN 计算，经 Pathways 实现 540B)
  → Chinchilla (2022, ★计算最优 ~20 tokens/param 法则)
  → Gemini 1.0/1.5 (2023, ★原生多模态，1M 上下文)
```
Google 的角色主要是**奠基性的**（Transformer、Chinchilla）和**系统层面的**（Pathways、长上下文基础设施）。其架构创新较早；其 2024 年后的贡献更多在于多模态与规模，而非模块级的新颖性。

### DeepSeek
```
DeepSeek-V2 (2024, ★MLA — 低秩 KV 压缩)
  → DeepSeek-V3 (2024, ★无辅助损失的 MoE 均衡 + MTP)
  → DeepSeek-R1 (2025, ★GRPO RL → 涌现推理，无需人工 CoT)
  → DeepSeek-V3.2 (2025, ★DSA 稀疏注意力 + 将 RL 规模化到 GPT-5 水平)
  → DeepSeek-V4 (2026, ★混合 CSA+HCA 注意力 + mHC + Muon；在 V3.2 KV 缓存 10% 的开销下支持 1M 上下文)
```
DeepSeek 是 **2024–2026 被模仿最多的实验室**。其三项创新（MLA、无辅助损失 MoE、MTP）定义了开源旗舰模板；R1 重置了推理训练领域；DSA（V3.2）是其在 MLA 之后的下一步注意力演进，并被 **GLM-5 采纳**（见跨实验室箭头）；V4 将注意力路线延伸至 CSA+HCA（混合稀疏/压缩）并采用了 Muon 优化器。

### Qwen（阿里巴巴）
```
Qwen (2023, 稠密仅解码器，多语言)
  → Qwen2 / 2.5 (2024, GQA + MoE 变体，YaRN 长上下文)
  → Qwen3 (2025, ★统一思考/非思考模式 + ★思考预算)
```
Qwen 是**共识技术栈的参照**（它使用现成的阶段 2 组件）。其 2025 年的独特贡献是*统一模式*的推理服务范式以及显式的思考预算控制。

### NVIDIA
```
Nemotron-4 340B (2024, ★合成数据对齐流水线)
  → Nemotron-H (2025, ★Mamba-Transformer 混合 + 深度上扩展)
  → Llama-Nemotron (2025, 推理模式切换，蒸馏版)
NV-Embed (2024, 以解码器作编码器用于嵌入)
```
NVIDIA 的架构押注在于**混合**（Nemotron-H，Mamba+注意力）；其对齐押注在于**完全开放的合成数据**（Nemotron-4 的奖励/SFT 模型也一并发布）。

### MiniMax
```
MiniMax-01 (2025, ★Lightning Attention — 线性注意力 + softmax 混合，1M+ 上下文)
  → MiniMax-M3 (2026, ★MSA — 分块稀疏 softmax 注意力；从线性转向稀疏)
```
两代旗舰，**两种不同的高效注意力机制**。MiniMax-01 押注线性注意力；M3 则转向分块稀疏 softmax（MSA：一个索引分支（Index Branch）为每个 GQA 组选择 top-k KV 块，主分支（Main Branch）精确地对这些块做注意力）。实验室内部从线性到稀疏的转向，是 2026 转向最清晰的证据。

### GLM（智谱 AI / 清华）
```
GLM / GLM-130B (2021–22, ★自回归填空目标)
  → ChatGLM (2022–23, 收敛到仅解码器 + CLM)
  → GLM-4 (2024, 稠密 + MoE，多模态)
  → GLM-4.5 (2025, ★混合推理 思考/直接，MoE 355B/32B，23T tokens，RL 后训练)
  → GLM-5 (2026, ★采纳来自 DeepSeek 的 DSA + ★异步 RL 基础设施 + 智能体 RL 算法)
```
GLM 早期独特的贡献（填空）被放弃而转向 CLM；其 2025 年的贡献是**混合推理 + ARC** 后训练的收敛；GLM-5 在架构上最引人注目的事实是**采纳了 DeepSeek 的 DSA**（一次直接的跨实验室注意力采纳），外加异步智能体 RL 基础设施。**截至 2026 年 6 月，arXiv 上不存在 GLM-5.2 论文**（见模块 3.6）。

### Moonshot / Kimi（本次修订新增）
```
Kimi K1.5 (2025, ★面向推理的 RL 规模化，无 MCTS/价值/PRM，long2short)
  ├─ 规模/智能体路线 ─→ Kimi K2 (2025, ★MuonClip 优化器 + QK-clip，1T/32B MoE，智能体 RL)
  │                            └→ Kimi K2.5 (2026, ★文本-视觉联合 + Agent Swarm)
  └─ 效率路线 ────→ Kimi Linear (2025, ★KDA 线性注意力 + MLA 混合)
```
从 K1.5 推理基座出发的两条路线：规模+智能体（K2→K2.5）和效率（Kimi Linear）。K2 的 **MuonClip** 是本课程中唯一的优化器级创新；Kimi Linear 的 **KDA** 是"线性注意力胜过全注意力"最强有力的论断。

---

## 跨实验室理念采纳箭头（真正的主线）

SVG 中的红/蓝虚线箭头追溯了一个理念的起源以及哪些实验室采纳了它。这些是使课程相互交织、而非七段孤立历史的*贯穿主线*：

### 1. MLA → 各家（注意力效率）
- **起源：** DeepSeek-V2 (2024)。
- **采纳者：** Kimi Linear (2025) 明确将 KDA *与 MLA* 混合。更广义的低秩 KV 压缩理念影响了 2025 年各实验室的长上下文设计。
- **参见：** [3.1](../03-lab-architectures/02-deepseek/), [3.7](../03-lab-architectures/07-moonshot/)。

### 2. 混合注意力（线性/SSM + softmax）在 4 家实验室间收敛
- **起源：** Mamba (2023, [2.6](../02-architecture-innovations/06-alternative-architectures/)) 确立了选择性 SSM；Jamba (2024) 首次实现混合。
- **独立收敛于：** MiniMax-01（Lightning Attention, [3.5](../03-lab-architectures/05-minimax/)）、Nemotron-H（Mamba+Transformer, [3.4](../03-lab-architectures/03-nvidia/)）、Kimi Linear（KDA+MLA, [3.7](../03-lab-architectures/07-moonshot/)），以及（部分地）GLM-4.5。
- **模式：** "以线性层为主以获得 O(T) 计算 + 周期性 softmax 注意力以实现精确回忆。" 四家实验室独立到达此处，是其成为 2025 长上下文默认方案的最强信号。

### 3. 推理 RL → 统一思考模式（3 家实验室）
- **起源：** DeepSeek-R1 (2025, GRPO) + Kimi K1.5 (2025, RL 规模化)——同期。
- **采纳/精炼者：** Qwen3（★统一思考/非思考 + 思考预算, [3.3](../03-lab-architectures/04-qwen/)）、Llama-Nemotron（推理开关, [3.4](../03-lab-architectures/03-nvidia/)）、GLM-4.5（混合推理, [3.6](../03-lab-architectures/06-glm/)）。
- **模式：** 认识到维护*分离的*对话模型与推理模型是浪费的 → 一个模型带有可切换的推理深度。三家以上实验室收敛 = 2025 默认方案。

### 4. 智能体数据合成 + 环境 RL（后训练收敛）
- **起源：** DeepSeek-V3.2 (2025, "大规模智能体任务合成流水线")。
- **同期见于：** Kimi K2 (2025, "大规模智能体数据合成流水线与联合 RL")、GLM-4.5 (2025, "RL 后训练" + 侧重 ARC)。
- **模式：** 后训练正从*基于偏好的对齐*（RLHF/DPO, [4.3](../04-training-and-alignment/03-alignment/)）转向用于智能体/工具使用能力的*环境交互 RL*。

### 5. Chinchilla → 过度训练（训练定律主线）
- **起源：** Chinchilla (2022, ~20 tok/param)。
- **采纳/扩展者：** 基本上每家 2024 年后的实验室（Llama-3 ~214 tok/param、GLM-4.5 在 23T tokens 上 ~65 tok/param 等）——即"为更廉价的推理而过度训练小模型"这一转向。
- **参见：** [4.1](../04-training-and-alignment/01-scaling-laws/)。

### 6. MoE 作为旗舰 FFN
- **起源：** Sparse MoE (Shazeer 2017) → Switch (2021) → DeepSeekMoE（共享+细粒度, 2024）。
- **采纳者：** DeepSeek-V3/V3.2/V4、Qwen2.5-MoE/Qwen3、GLM-4.5/5、Kimi K2、(Llama-4)。到 2025 年，基本上每个旗舰都是 MoE。
- **参见：** [2.5](../02-architecture-innovations/05-mixture-of-experts/)。

### 7. DSA（DeepSeek Sparse Attention）→ GLM-5 (2026, 新增)
- **起源：** DeepSeek-V3.2 (2025, ★DSA)。
- **采纳者：** **GLM-5** (2026)——据 GLM-5 摘要，它"采用 DSA 以显著降低训练与推理成本。"这是一次明确的、具名的跨实验室注意力采纳：GLM 使用了 DeepSeek 的稀疏注意力设计，而非自行发明。
- **参见：** [3.1](../03-lab-architectures/02-deepseek/), [3.6](../03-lab-architectures/06-glm/)。

### 8. Muon 优化器 (2026, 新增)
- **起源：** Kimi K2 (2025, ★MuonClip = Muon + QK-clip)。
- **采纳者：** **DeepSeek-V4** (2026)——据其摘要，V4 使用"Muon 优化器以实现更快收敛与更高训练稳定性。"两家独立实验室（Moonshot、DeepSeek）如今都在旗舰规模上使用 Muon 变体优化器 = 有力证据表明 Muon 正在 2026 前沿训练中取代 AdamW。
- **参见：** [3.7](../03-lab-architectures/07-moonshot/), [3.1](../03-lab-architectures/02-deepseek/)。

### 9. 面向 1M 上下文的分块稀疏 softmax 注意力 (2026, 新增)
- **起源：** DeepSeek-V3.2（DSA, 2025）开启了稀疏注意力路线；DeepSeek-V4（CSA+HCA, 2026）与 MiniMax-M3（MSA, 2026）对其进行了延伸。
- **收敛于：** **DeepSeek-V4**（CSA+HCA 混合）、**MiniMax-M3**（MSA — 索引分支选择 top-k KV 块，主分支精确做注意力），两者均用于常规的 1M-token 服务。值得注意的是，MiniMax 在此*转向*：从线性注意力的押注（M-01）转向稀疏 softmax（M3）。
- **模式：** 2025 年的"线性/混合注意力"浪潮（MiniMax-01、Nemotron-H、Kimi Linear），对至少部分实验室而言，正让位于 2026 年的"分块稀疏 softmax"浪潮——在关键处保留精确注意力，跳过不重要的块。两种途径并存。
- **参见：** [3.1](../03-lab-architectures/02-deepseek/), [3.5](../03-lab-architectures/05-minimax/)。

---

## 如何使用本图谱

1. **挑选一项创新**（一个 ★）并跟随其采纳箭头，看它如何传播。
2. **挑选一家实验室**并阅读其纵向谱系，看它自身的理念如何演进。
3. **注意那些收敛之处**（箭头在同一年落在多家实验室上）——那些就是成为默认方案的理念。上述四大收敛（混合注意力、统一思考模式、智能体 RL 后训练、MoE）即 2025 年的共识。
4. **交叉对照**每个方框与其对应模块（3.1–3.7），以获取基于论文的细节。

## 来源说明

创新标注（★）取自以下论文的**摘要**（已完整阅读）：DeepSeek-V2/V3/R1/V3.2、Qwen3、Nemotron-4/H、MiniMax-01、GLM-4.5、Kimi K1.5/K2/Linear/K2.5。对于 PaLM、Chinchilla、Gemini 以及阶段 2 的各组件论文，标注取自各模块中所引用的摘要/PDF。跨实验室采纳箭头是根据论文中明确的交叉引用推断而来（例如 Kimi Linear 的摘要指出它混合了"KDA and Multi-Head Latent Attention (MLA)"）——当某项采纳是推断而非明述时，模块正文中会予以说明。
