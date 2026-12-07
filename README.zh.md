# 现代 LLM 学习 —— 一份以论文为先、以图解为本的课程

> 一份自成体系、带有明确观点的课程，追溯现代大语言模型（LLM）从原始 Transformer（2017）一直到 DeepSeek、Google、NVIDIA、Qwen、MiniMax、GLM 等机构在 2025–2026 年间推出的架构创新。
>
> 每一节都围绕**论文本身**展开：我们下载论文，概述它*实现了什么*，然后剖析*如何实现* —— 即数学原理、相对于前人工作的架构差异，以及让它成功训练的工程技巧。每个概念都配有手绘的 **SVG 图解**，让直觉在公式之前先行建立。

---

## 如何使用本仓库

> **想要渲染后、可点击的视图？** 打开 **[`index.zh.html`](./index.zh.html)** —— 交互式 **Atlas**：搜索 70+ 项创新、按实验室/年份/类型筛选、沿 2017→2026 时间线浏览，并进入任意模块。在模块页中，悬停或点击带下划线的技术术语，会打开浮动创新卡片：一句话解释、为何重要、来源标识与相关概念。也可以打开 **[星座图](./assets/interactive-graph.html)**，获得可平移/缩放、带详情抽屉与深链接的知识地图。这些 `.html` 页面由 `python assets/build_rendered.py` 从 `.md` 源文件生成 —— 编辑 `.md` 后重新运行构建即可。页面右上角有 **EN | 中文** 语言切换。

1. **从路线图开始** → [`00-roadmap/roadmap.zh.md`](./00-roadmap/roadmap.zh.md)。它按依赖顺序排列各篇论文（你必须先理解 RoPE 才能看懂 DeepSeek-V2 的 MLA；必须先理解 MoE 才能看懂 DeepSeek-V3 / Qwen-MoE）。
2. **先看全局** → [`00-roadmap/lab-evolution-paths.zh.md`](./00-roadmap/lab-evolution-paths.zh.md) 追溯每个实验室的模型谱系，标注创新点（★）并绘制跨实验室采纳的箭头。也可以交互式地探索 → [`assets/interactive-graph.html`](./assets/interactive-graph.html)（在浏览器中打开；点击节点查看每个想法是什么以及它与什么相连）。
3. **自顶向下阅读。** 每个模块文件夹包含一个 `README.md`（讲解）以及一个 `papers/` 子文件夹，里面是下载的 PDF。图解位于 `assets/svg/` 并以内联方式嵌入。
4. **把 SVG 当作主干。** 它们被设计成可以独立阅读 —— 在浏览器中打开即可。markdown 文字是对图解的注解。
5. **论文在本地有镜像** 存放在每个模块的 `papers/` 目录中（主副本在 `assets/papers/`），因此资料可离线使用。ArXiv ID 在各处均有引用，以便你随时获取最新版本。
6. **维护/更新本仓库** → [`MAINTENANCE.zh.md`](./MAINTENANCE.zh.md) 给出了添加新论文/模型的精确流程，同时保持课程的关键特性：每一处讲解都以论文本身为依据。

## 完整性原则

**本课程中的每一处讲解都以其所描述的论文为依据** —— 写作前会完整阅读摘要，当论文对某个细节避而不谈时，模块会明确指出，而不是妄加推断。模块使用内联的溯源短语（"据摘要"、"论文指出"、"摘要未说明 X；请参阅 PDF"）。当早期版本做出无依据的断言时，会用可见的 **更正说明（Correction note）** 标记修正（参见 [模块 3.6](./03-lab-architectures/06-glm/) 的 GLM-4.5 部分）。

**各阶段的溯源状态：**
- **第一阶段（基础）** 和 **第二阶段（组件）** 模块描述的是成熟的论文，其机制（RoPE 旋转恒等式、DPO 闭式推导、FlashAttention 分块等）均依据论文公式复现，并在文献中已稳定多年。这些模块以权威 PDF（已下载到本地）和标准教材论述为依据；内联公式均出自论文本身。
- **第三阶段（实验室）** 和 **第四阶段（训练）** 模块在 2025–2026 更新中新增或修订，带有逐节的 "Source: abstract of [arXiv id]"（来源：[arXiv id] 的摘要）注释，并在关键处附有逐字引用。这些是最新近的模块，也是溯源纪律最关键之处（断言变化很快）。
- 当任一模块陈述了论文不支持的内容时，课程的政策是予以标注（参见 GLM-4.5 更正），而不是让其隐而不宣。

## 仓库地图

```
ModernLLMLearning/
├── 00-roadmap/                     学习路径 + 实验室演进/谱系图
│   ├── roadmap.md                  按依赖顺序排列的论文学习路径
│   └── lab-evolution-paths.md      各实验室谱系（★ 创新点）+ 跨实验室采纳箭头
├── 01-foundations/                 Transformer、BERT、GPT、T5 —— 共同的基底
│   ├── 01-attention-is-all-you-need/
│   ├── 02-transformer-anatomy/     （无论文 —— 我们自己的深度解析）
│   ├── 03-bert/
│   ├── 04-gpt-family/
│   └── 05-t5/
├── 02-architecture-innovations/    每个现代模型都会混用的组件级进展
│   ├── 01-positional-encoding/     RoPE、ALiBi、NoPE
│   ├── 02-normalization/           LayerNorm → RMSNorm、Pre-LN、DeepNorm
│   ├── 03-attention-efficiency/    FlashAttention(−2/−3)、MQA、GQA、滑动窗口
│   ├── 04-activation-functions/    GLU 变体、SwiGLU
│   ├── 05-mixture-of-experts/      稀疏 MoE、GShard、Switch Transformer、共享专家
│   └── 06-alternative-architectures/ Mamba / SSM、线性注意力、混合架构
├── 03-lab-architectures/           各实验室如何将上述内容组装成旗舰模型
│   ├── 01-google/                  PaLM、Gemini、Chinchilla
│   ├── 02-deepseek/                V2 (MLA)、V3、R1、V3.2 (DSA)、V4、V4.1-Flash (CED/CSA2)
│   ├── 03-nvidia/                  Nemotron-4、Nemotron-H、Llama-Nemotron、NV-Embed
│   ├── 04-qwen/                    Qwen → Qwen2.5 → Qwen3 → Qwen4（线性+稀疏混合）
│   ├── 05-minimax/                 MiniMax-01（线性）、M3（MSA）、M4（MSA2 + MFlashKV）
│   ├── 06-glm/                     ChatGLM → GLM-4 → GLM-4.5 → GLM-5
│   └── 07-moonshot/                Kimi K1.5、K2、Kimi Linear (KDA)、K2.5、K3、K3.1 Pro（Gated DSA）
├── 04-training-and-alignment/      模型如何被*制造* —— 数据、规模与对齐
│   ├── 01-scaling-laws/            Kaplan、Chinchilla
│   ├── 02-pretraining/             分词、数据混合、课程
│   ├── 03-alignment/               RLHF、Constitutional AI、DPO、RLAIF
│   └── 04-reasoning/               CoT、自一致性、DeepSeek-R1 / o1 风格的 RL
├── 05-inference-and-serving/       模型如何被*服务* —— vLLM、SGLang、TensorRT-LLM
│   ├── 01-vllm-pagedattention/     PagedAttention（KV 缓存的操作系统式分页）
│   ├── 02-sglang-radixattention/   RadixAttention（共享前缀的 KV 复用）
│   ├── 03-scheduling-chunked-prefill/ SARATHI、DistServe（预填充/解码调度）
│   ├── 04-speculative-decoding/    Medusa、EAGLE（预测 k 个 token，一遍验证）
│   └── 05-attention-kernels/       FlashInfer、TensorRT-LLM（服务内核）
├── innovations/                     每项创新一个生成的详解页（EN + 中文）
├── assets/
│   ├── data/innovations.json        创新/实验室/模块/图谱的规范数据（EN+ZH）
│   ├── data/innovations.js          由 JSON 生成的浏览器数据包
│   ├── site.css / doc.css / atlas.css / graph.css   共享设计系统
│   ├── site.js / doc.js / atlas.js / graph.js       Atlas + 阅读器 + 图谱运行时
│   ├── papers/                     所有 PDF 的主镜像
│   ├── svg/                        所有图解（也内联嵌入每个模块）
│   ├── interactive-graph.html      交互式星座图（在浏览器中打开）
│   ├── download_papers.sh          （重新）下载所有 PDF 的脚本
│   ├── paper_index.md              所有论文的主清单，含 ArXiv ID + 路径
│   └── glossary.md                 跨章节术语（MLA、MTP、GRPO、YaRN 等）
└── MAINTENANCE.md                  如何添加新论文/模型（更新流程）
```

## 每个模块通用的约定

每个模块的 `README.md` 都遵循同一模板，因此你总能知道去哪里找信息：

| 章节 | 回答的问题 |
|---|---|
| **TL;DR** | 一段话说明"这篇论文改变了什么？" |
| **此前的问题** | 它所回应的前沿状态 |
| **它实现了什么** | 可度量的结果（基准、规模、能力） |
| **工作原理** | 机制 —— 公式 + 文字，对应 SVG 图解 |
| **架构差异** | 一张表：*之前 → 之后*，让差异一目了然 |
| **为何重要 / 影响** | 哪些 2024–2026 的模型仍在使用这一技巧 |
| **图解** | 内联 SVG + 指向独立文件的链接 |
| **论文** | ArXiv ID、链接、本地路径 |

## 关于范围与时效性的说明

本课程以**架构**创新为锚点（这是用户明确的要求），而非基准排行榜。我们偏爱其想法被多个实验室*复用*的论文，胜过一次性的 SOTA 报告。截止时间反映用户的日期（2026 年末）；当某个实验室发布了多代模型时，我们追溯其主线（例如 DeepSeek V2→V3→R1→V4→V4.1-Flash、Qwen→Qwen2.5→Qwen3→Qwen4、MiniMax-01→M3→M4）。

当一个模型的完整细节仅见于技术报告（而非经同行评审的论文）时，我们引用该报告，并明确区分哪些是*声称的*、哪些是*复现/验证过的*。

---

**从这里开始 →** [`00-roadmap/roadmap.zh.md`](./00-roadmap/roadmap.zh.md)
