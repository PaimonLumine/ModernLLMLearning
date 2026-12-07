# 术语表与跨模块概念

各模块通用缩写与术语的快速参考。每个条目均指向对其进行深入定义的模块。

## A

- **Agent Swarm** — Kimi K2.5 的自主并行智能体编排框架；将任务分解为可并发执行的异构子问题。 → [3.7](../03-lab-architectures/07-moonshot/)
- **ALiBi** — 带线性偏置的注意力（Attention with Linear Biases）。一种位置编码方式，通过向注意力 logits 添加与距离成正比的偏置来实现；具有干净的外推性（length extrapolation）。最终被 RoPE+YaRN 取代而失去采用度。 → [2.3](../02-architecture-innovations/01-positional-encoding/)
- **Attention Residuals（AttnRes）** — Kimi K3 对单一残差流的深度轴替代：每层用可学习伪查询对 embedding 与前序层输出做注意力加权。Block AttnRes（8 块 × 12 层）把内存从 `O(Ld)` 降到 `O(Nd)`。 → [3.7](../03-lab-architectures/07-moonshot/)
- **Alignment** — 对齐（alignment），即通过后训练使基座模型遵循指令 / 拒绝有害请求。方法包括 RLHF、Constitutional AI、DPO。 → [4.3](../04-training-and-alignment/03-alignment/)
- **ARC** — 智能体、推理、编码（Agentic, Reasoning, Coding）。GLM-4.5 对其三项核心能力的定位。 → [3.6](../03-lab-architectures/06-glm/)
- **Autoregressive blank filling** — 自回归空白填充（autoregressive blank filling），GLM 最初的预训练目标（掩码若干 token 区间，在双向上下文中自回归地生成它们）。属历史目标；GLM 旗舰模型现已改用 CLM。 → [3.6](../03-lab-architectures/06-glm/)

## B

- **BPE** — 字节对编码（Byte-Pair Encoding）。标准的子词分词方法（迭代地合并最频繁的字节对）。 → [4.2](../04-training-and-alignment/02-pretraining/)
- **BERT** — 仅编码器 / 双向 / MLM 分支。 → [1.2](../01-foundations/03-bert/)

## C

- **CED** — 因果编码器–解码器（Causal Encoder–Decoder，DeepSeek-V4.1-Flash）。40 层中的下 20 层构成因果编码器；解码器全局 KV 从编码器最终隐藏状态投影，因此预填充只跑一半层（预填充 8B 激活 vs 解码 16B 激活）。 → [3.1](../03-lab-architectures/02-deepseek/)
- **Chinchilla** — (1) 70B 参数模型；(2) 计算最优缩放律（约 20 tokens/参数）。 → [3.2](../03-lab-architectures/01-google/), [4.1](../04-training-and-alignment/01-scaling-laws/)
- **CLM** — 因果语言建模（Causal Language Modeling）。预测下一个 token；GPT/仅解码器模型的目标函数。 → [1.3](../01-foundations/04-gpt-family/)
- **CoT** — 思维链（Chain-of-Thought）。通过逐步推理示例进行提示。 → [4.4](../04-training-and-alignment/04-reasoning/)
- **Constitutional AI** — 基于成文"宪法"通过 AI 反馈进行对齐的方法。 → [4.3](../04-training-and-alignment/03-alignment/)
- **Continuous batching** — 连续批处理（continuous batching，又称 iteration-level / in-flight batching），在每个解码步接入/驱逐请求，而不是等待整批处理完成；从而保持 GPU 饱和。 → [5.1](../05-inference-and-serving/01-vllm-pagedattention/), [5.3](../05-inference-and-serving/03-scheduling-chunked-prefill/)
- **CSA / HCA** — 压缩稀疏注意力（Compressed Sparse Attention）/ 重度压缩注意力（Heavily Compressed Attention）。DeepSeek-V4 在混合架构中组合使用的两种高效注意力机制，用于支持 1M token 上下文。据摘要，其中并未定义这些机制的具体细节。 → [3.1](../03-lab-architectures/02-deepseek/)
- **CSA2** — 压缩稀疏注意力 2（Compressed Sparse Attention 2，DeepSeek-V4.1-Flash）。在 CSA 基础上加入**跨层 KV 与索引复用**：层以 Full / Reindex / Reuse 三种模式运行，分层稀疏索引器把深层索引器限制在候选池内。全局 KV：890 B/token。 → [3.1](../03-lab-architectures/02-deepseek/)
- **Chunked prefill** — 分块预填充（chunked prefill），将一个预填充请求切分为等大的块，使解码能够"搭便车"（piggyback）到计算饱和的预填充批次上（SARATHI）。 → [5.3](../05-inference-and-serving/03-scheduling-chunked-prefill/)

## D

- **DeepNorm** — 一种 post-LN 变体，带有残差缩放 α 与匹配的初始化；在 1000+ 层下保持稳定。 → [2.1](../02-architecture-innovations/02-normalization/)
- **DSA** — DeepSeek 稀疏注意力（DeepSeek Sparse Attention，DeepSeek-V3.2）。一种在长上下文场景下降低*计算*复杂度的稀疏注意力（与 MLA 在*显存*轴上的压缩互补）。据摘要，其中并未指明具体的稀疏模式。 → [3.1](../03-lab-architectures/02-deepseek/)
- **DSpark** — DeepSeek 的生产级推测解码 drafter（Cheng 等，2026）。属于*服务系统*组件（而非基座模型）：一个**半自回归**（semi-autoregressive）drafter（并行骨干 + 轻量级 Markov/RNN 序列头）加上**置信度调度验证**（confidence-scheduled verification，经校准的置信度头 + 硬件感知前缀调度器）。与 DeepSeek-V4（预览版）基座模型协同部署；取代了 MTP-1 服务基线；在真实流量下为单用户带来 60–85% 的加速。未列入 arXiv（来自 PDF）。 → [5.4](../05-inference-and-serving/04-speculative-decoding/), [3.1](../03-lab-architectures/02-deepseek/)
- **DPO** — 直接偏好优化（Direct Preference Optimization）。通过 RLHF 的闭式解直接在偏好数据上训练策略；无需奖励模型，也无需 PPO。 → [4.3](../04-training-and-alignment/03-alignment/)
- **DUS** — 深度向上扩展（Depth-Up-Scaling）。向预训练模型中插入新层，然后继续预训练。 → [3.4](../03-lab-architectures/03-nvidia/)

## E

- **Engram** — DeepSeek-V4.1-Flash 的"稀疏访问条件记忆"：在 552B 主干之外，以查找式记忆轴提供 **196B** 参数。论文命名了该机制，但摘要未详述查找/门控细节。 → [3.1](../03-lab-architectures/02-deepseek/)

## F

- **FFN** — 前馈网络（Feed-Forward Network）。逐位置的 MLP 子层（参数/知识所在之处）。 → [1.0](../01-foundations/02-transformer-anatomy/)
- **FP4 KV 缓存** — 以 4-bit 浮点存储主 KV 缓存（DeepSeek-V4.1-Flash；MiniMax-M4 对路由专家与索引器使用块缩放 FP4）。这是 2026 长上下文设计容量削减的轴之一。 → [3.1](../03-lab-architectures/02-deepseek/), [3.5](../03-lab-architectures/05-minimax/)
- **Forge** — MiniMax-M4 的后训练基础设施：百万 token 多轮 rollout、28 个领域专家、原地 prefill/decode 热切换、Fast MegaEngine 长尾解码，以及基于增量的专家热切换。 → [3.5](../03-lab-architectures/05-minimax/)
- **FlashAttention** — IO 感知的融合注意力核；从不在 HBM 中物化 T×T 矩阵。 → [2.4](../02-architecture-innovations/03-attention-efficiency/)
- **Hardware-aware prefix scheduler** — 硬件感知前缀调度器（hardware-aware prefix scheduler），DSpark 的验证长度选择器。将每个请求的验证长度建模为一个全局吞吐量最大化问题 `Θ = τ · SPS(B)`（期望接受数 × 经 profiling 的引擎每秒步数），通过按累积存活概率 `∏ c_i` 对草稿 token 排序来贪心求解。在生产环境中它*异步*运行（截断长度 `K` 由两步之前的置信度近似），以保持与 CUDA-graph replay / Zero-Overhead Scheduling 兼容，同时仍是无损的。
  → [5.4](../05-inference-and-serving/04-speculative-decoding/)

## G

- **Gated DeltaNet** — 带门控的线性注意力 / delta-rule 家族，Qwen4 在 40 层中的 30 层使用（V 32 头、QK 16 头、头维 128）。以循环状态替代增长的 KV 缓存。 → [3.3](../03-lab-architectures/04-qwen/)
- **Gated DSA** — 门控 DeepSeek 稀疏注意力（Gated DeepSeek Sparse Attention）。Kimi K3.1 Pro 用它替换 K3 的稠密 Gated MLA 全局层：32 个索引头、头维 128、Top-K 2048。这是 2026 年对 DeepSeek 稀疏注意力路线的又一次采纳。 → [3.7](../03-lab-architectures/07-moonshot/)
- **GLU** — 门控线性单元（Gated Linear Unit）。`(xW₁ ⊙ σ(xW₂))` — 一个学习得到的、数据相关的门控。SwiGLU = 用 silu 的 GLU。 → [2.2](../02-architecture-innovations/04-activation-functions/)
- **GQA** — 分组查询注意力（Grouped-Query Attention）。K/V 头在若干组 Q 头之间共享；在 MHA↔MQA 之间插值。2023 年后的通用默认。 → [2.4](../02-architecture-innovations/03-attention-efficiency/)
- **GRPO** — 组相对策略优化（Group Relative Policy Optimization）。无需 critic 的 PPO（采用组内相对基线）；R1 所用的 RL 方法。 → [4.4](../04-training-and-alignment/04-reasoning/)

## K

- **KDA** — Kimi Delta 注意力（Kimi Delta Attention）。一种线性注意力模块，用更细粒度的门控扩展 Gated DeltaNet；在 Kimi Linear 中与 MLA 混合。据摘要，它声称在公平比较下*优于*全注意力。 → [3.7](../03-lab-architectures/07-moonshot/)
- **KV cache** — 解码时缓存所有历史 token 的 K、V；即长上下文的显存开销。 → [1.0](../01-foundations/02-transformer-anatomy/), [2.4](../02-architecture-innovations/03-attention-efficiency/)

## L

- **LayerNorm** — 使用 μ 和 σ² 在每个 token 的特征维度上做归一化。 → [2.1](../02-architecture-innovations/02-normalization/)
- **Lightning Attention** — MiniMax 的硬件高效线性注意力核。 → [3.5](../03-lab-architectures/05-minimax/)
## M

- **Mamba** — 选择性状态空间模型；输入相关的递推，O(T) 计算量。 → [2.6](../02-architecture-innovations/06-alternative-architectures/)
- **MLA** — 多头潜在注意力（Multi-head Latent Attention，DeepSeek-V2）。缓存一个极小的低秩 KV 潜变量；约 10–20× 的 KV-cache 削减。2024 年最大的注意力变革。 → [3.1](../03-lab-architectures/02-deepseek/)
- **MLM** — 掩码语言建模（Masked Language Modeling）。BERT 的目标函数。 → [1.2](../01-foundations/03-bert/)
- **mHC** — 流形约束超连接（Manifold-Constrained Hyper-Connections，DeepSeek-V4）。增强传统残差连接；据摘要，是一种带流形约束的、可学习的多层跳跃连接变体。 → [3.1](../03-lab-architectures/02-deepseek/)
- **MoE** — 混合专家（Mixture of Experts）。路由器将每个 token 发送到 N 个 FFN 专家中的 top-k 个；在不增加 FLOPs 的情况下扩展参数量。 → [2.5](../02-architecture-innovations/05-mixture-of-experts/)
- **MoonViT-V2** — Kimi K3 的原生视觉编码器：27 层、约 0.4B ViT，**从零用下一 token 预测训练**（不用 SigLIP 初始化），2×2 pixel shuffle，图像/视频共享参数，支持最高 3584×3584 输入。 → [3.7](../03-lab-architectures/07-moonshot/)
- **MQA** — 多查询注意力（Multi-Query Attention）。所有 Q 头共享同一个 K/V 头。 → [2.4](../02-architecture-innovations/03-attention-efficiency/)
- **MSA** — MiniMax 稀疏注意力（MiniMax Sparse Attention，MiniMax-M3）。在 GQA 之上构建的块级稀疏注意力：Index Branch 为每个 GQA 组打分并选出 top-k 个 KV 块；Main Branch 精确地关注被选中的块。在 1M 上下文下实现 28.4× 计算量降低。 → [3.5](../03-lab-architectures/05-minimax/)
- **MSA2** — MiniMax 稀疏注意力 2（MiniMax Sparse Attention 2，MiniMax-M4）。保留双分支设计，但加入共享 KV 的 MQA（128 Q : 1 KV，每层一个 256 维向量）、16-token 块（`k=128`，2,048-token 预算）、16 头压缩索引器，以及 2 层索引器前瞻。 → [3.5](../03-lab-architectures/05-minimax/)
- **MFlashKV** — MiniMax-M4 的 SSD 后端 KV 存储：冷历史放在本地/远程 SSD，HBM 保留索引/固定块/缓存，GPU 驱动异步 I/O 让读取与计算重叠。 → [3.5](../03-lab-architectures/05-minimax/)
- **MOPD** — 多教师同策略蒸馏（Multi-Teacher On-Policy Distillation，MiniMax-M4）。学生在策略上采样轨迹；每个领域专家为同一批 token 打分；被裁剪的专家–学生 log-prob 差作为 token 级优势。把 28 个 RL 专家合并成一个模型。 → [3.5](../03-lab-architectures/05-minimax/)
- **MSynth** — MiniMax-M4 的自动化 RL 任务合成：Harbor 格式的标准 `(Query, World, Verifier)` 任务，加上 Mill 的 `Author → Solver → Reviewer` 精炼循环。 → [3.5](../03-lab-architectures/05-minimax/)
- **MTP** — 多 token 预测（Multi-Token Prediction）。在每个位置预测前方 D+1 个 token；提供更丰富的训练信号 + 可作推测解码头。 → [3.1](../03-lab-architectures/02-deepseek/)
- **Muon** — 一种优化器（超越 AdamW），被 DeepSeek-V4 采用（Kimi K2 则以 MuonClip 的形式采用），用于在前沿规模下实现更快收敛与训练稳定性。 → [3.1](../03-lab-architectures/02-deepseek/), [3.7](../03-lab-architectures/07-moonshot/)
- **MuonClip** — Kimi K2 的优化器：Muon + "QK-clip" 技术，用于解决训练不稳定（注意力 logit 发散）问题。据摘要，K2 训练了 15.5T tokens 且"零 loss spike"。 → [3.7](../03-lab-architectures/07-moonshot/)

## N

- **n-gram embedding** — Qwen4 在第 2 层注入 **10,000,000** 个 bigram/trigram，作为一张 **20B** 参数的查找表，声称可在"不增加额外计算或加速器内存开销"的情况下提升质量。 → [3.3](../03-lab-architectures/04-qwen/)
- **NTP** — 下一 token 预测（Next-Token Prediction）。= CLM。 → [1.3](../01-foundations/04-gpt-family/)

## P

- **PagedAttention** — vLLM 的 KV-cache 显存管理：将缓存存储在非连续的定长块（页）中，通过页表按请求映射（类比操作系统的分页机制）。消除碎片化 + 支持零拷贝前缀共享。 → [5.1](../05-inference-and-serving/01-vllm-pagedattention/)
- **Per-Head Muon** — Kimi K3 的 Muon 变体：对每个注意力头的 Q/K/V 动量块分别做正交化，而非整个投影矩阵，从而均衡各头更新尺度。 → [3.7](../03-lab-architectures/07-moonshot/)
- **PPO** — 近端策略优化（Proximal Policy Optimization）。RLHF 中使用的 RL 方法；需要 critic。 → [4.3](../04-training-and-alignment/03-alignment/)
- **Pre-LN** — 在子层之前做归一化；残差路径干净；在深层下稳定。通用做法。 → [2.1](../02-architecture-innovations/02-normalization/)
- **Prefill / Decode** — LLM 推理的两个阶段。Prefill 处理整个 prompt（计算密集）；decode 每步生成一个 token（显存密集）。这种不对称性驱动了 5.3 中的调度技术。 → [5.3](../05-inference-and-serving/03-scheduling-chunked-prefill/)

## Q

- **Quantile Balancing（QB）** — Kimi K3 的无辅助损失 MoE 均衡：用专家分数 margin 的 `1−k/n` 分位数设置路由偏置，分位数由全局直方图经一次 all-reduce 估计。可扩展到 896 专家 / 16 激活。 → [3.7](../03-lab-architectures/07-moonshot/)
- **Qwen Sparse Attention** — Qwen4 的稀疏注意力层：16 个 Q 头、2 个 KV 头、头维 256、RoPE 维 64；MQA 索引器（4 个 Q 头、1 个共享 K 头、维 128）选择 **512 个块或 2,048 个 token** 的预算。用于 Qwen4 40 层中的 10 层。 → [3.3](../03-lab-architectures/04-qwen/)

## R

- **RadixAttention** — SGLang 的 KV-cache 复用：将缓存组织为共享前缀的基数树；具有公共前缀的请求复用已缓存的 KV 而非重新计算。 → [5.2](../05-inference-and-serving/02-sglang-radixattention/)
- **RLAIF** — 来自 AI 反馈的 RL（RL from AI Feedback，Constitutional AI 的偏好数据来源）。 → [4.3](../04-training-and-alignment/03-alignment/)
- **RLHF** — 来自人类反馈的 RL（RL from Human Feedback）。SFT → 奖励模型 → PPO。即 ChatGPT 的配方。 → [4.3](../04-training-and-alignment/03-alignment/)
- **RMSNorm** — 不做均值减法的 LayerNorm；更快，质量相同。通用做法。 → [2.1](../02-architecture-innovations/02-normalization/)
- **RoPE** — 旋转位置编码（Rotary Position Embedding）。按位置旋转 Q、K；相对位置由内积自然涌现。通用的位置编码（PE）。 → [2.3](../02-architecture-innovations/01-positional-encoding/)

## S

- **Shared expert** — 共享专家（shared expert），始终激活的 MoE 专家，承载通用知识；被路由的专家则各司其职。 → [2.5](../02-architecture-innovations/05-mixture-of-experts/)
- **SiTU-GLU** — Sigmoid Tanh Unit GLU（Kimi K3）：对 Swish 门与 up 分支都施加 `β·tanh(x/β)` 软上限，在保留 SwiGLU 近原点响应的同时限制激活幅度。K3 使用 `β1=4`（门）、`β2=25`（up）。 → [3.7](../03-lab-architectures/07-moonshot/)
- **Stable LatentMoE** — Kimi K3 的 MoE：路由专家在 3,584 维潜在空间（模型宽度一半）中运算，2 个共享专家保持全宽；up-projection 前加 RMSNorm、SiTU-GLU，并用 Quantile Balancing 做 16/896 路由。 → [3.7](../03-lab-architectures/07-moonshot/)
- **SWA Bounded Replay** — DeepSeek-V4.1-Flash 对缺失滑动窗口 KV 的回退：只 replay 最后 `n_win` 个 token（而非 `L × n_win`），接受近似的 SWA 状态。这让 SWA KV 可以离开持久缓存，把持久 KV 降到 V4-Flash 的约 1/8。 → [3.1](../03-lab-architectures/02-deepseek/)
- **silu / Swish** — `x·σ(x)`；SwiGLU 中使用的激活函数。 → [2.2](../02-architecture-innovations/04-activation-functions/)
- **Semi-autoregressive generation** — 半自回归生成（semi-autoregressive generation），DSpark 的 drafter 设计：一个重型**并行骨干**（parallel backbone）在一次前向中产生全部 γ 个草稿 logits（草稿延迟 ≈ 与块大小无关），随后一个*轻量级序列头*（Markov 或 RNN）注入块内依赖，以阻止纯并行 drafter 的"后缀衰减"（suffix decay）。将并行容量（深层网络、高 position-1 准确率）与自回归的后缀连贯性相结合。 → [5.4](../05-inference-and-serving/04-speculative-decoding/)
- **Speculative decoding** — 推测解码（speculative decoding），用一个廉价草稿预测 k 个未来 token（独立模型、如 Medusa 的额外头、如 EAGLE 的特征级、或如 DSpark 的半自回归），在完整模型的一次前向中验证全部 k 个 token；接受最长正确前缀。若通过拒绝采样实现则为无损。2.2–3.6× 加速（Medusa/EAGLE）；DSpark 为生产级高并发服务增加了负载感知验证。 → [5.4](../05-inference-and-serving/04-speculative-decoding/)
- **STS** — 顺序温度缩放（Sequential Temperature Scaling，DSpark）。对置信度头的事后校准：在留出集上，通过逐位置的 1D 温度网格搜索（保序地）从左到右校准累积存活乘积 `∏_{i≤k} c_i`，将 ECE 从约 3–8% 降至约 1%，使调度器的期望接受数估计在绝对量级上准确。
  → [5.4](../05-inference-and-serving/04-speculative-decoding/)
- **SSM** — 状态空间模型（State-Space Model）。递推式 `h_t = A·h_{t-1} + B·x_t`；Mamba 使 A、B 依赖于输入（选择性）。 → [2.6](../02-architecture-innovations/06-alternative-architectures/)
- **SwiGLU** — `(silu(xW_up) ⊙ xW_gate)·W_down`；2022 年后通用的 FFN 激活函数。 → [2.2](../02-architecture-innovations/04-activation-functions/)

## T

- **TensorRT-LLM** — NVIDIA 的服务 SDK：融合核 + in-flight batching + FP8/INT4 量化。无单一 arXiv 论文（依据文档描述）。 → [5.5](../05-inference-and-serving/05-attention-kernels/)
- **Thinking mode / Thinking budget** — Qwen3 的统一设计：一个模型同时支持"思考"模式（长多步推理轨迹）与"非思考"模式（直接响应），可按查询切换；**thinking budget** 让用户自适应地分配推理算力。GLM-4.5 与 Llama-Nemotron 采用相同模式（混合推理）。 → [3.3](../03-lab-architectures/04-qwen/)
- **TTFT / TPOT** — 首 token 时间（Time To First Token，prefill 延迟）/ 每输出 token 时间（Time Per Output Token，decode 延迟）。两项服务 SLO 指标；解耦（disaggregation，DistServe）将二者分别协同优化。 → [5.3](../05-inference-and-serving/03-scheduling-chunked-prefill/)

- **Thinking mode / Thinking budget** — Qwen3 的统一设计：一个模型同时支持"思考"模式（长多步推理轨迹）与"非思考"模式（直接响应），可按查询切换；**thinking budget** 让用户自适应地分配推理算力。GLM-4.5 与 Llama-Nemotron 采用相同模式（混合推理）。 → [3.3](../03-lab-architectures/04-qwen/)

## Y

- **YaRN** — RoPE 的频率插值扩展，用于长上下文。 → [2.3](../02-architecture-innovations/01-positional-encoding/)

## 数值 / 规模（典型现代模型）

- `d_model` = 隐藏维度（如 4096–12288）
- `d_kv` = 每头 key/value 维度（如 128）
- `d_ff` = FFN 内部维度（SwiGLU 约为 2.67·d_model，ReLU 为 4·d_model）
- `n_heads` = query 注意力头数；`n_kv_heads` = K/V 头数（MHA 时 = n_heads，GQA 时 < n_heads，MQA 时为 1）
- `n_layers` = transformer 块数（32–120）
- `d_c` = MLA 的压缩 KV 潜在维度（≪ n_kv·d_kv）
- `N` = 总参数量；`D` = 训练 token 数；`C = 6·N·D` = 训练 FLOPs
