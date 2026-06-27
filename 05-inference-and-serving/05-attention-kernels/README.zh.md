# 服务用 attention 内核 — FlashInfer（与 TensorRT-LLM）

> **模块 5.5** · 内核层：服务需要能处理 PagedAttention（5.1）与 RadixAttention（5.2）所产生的*非连续、块稀疏、分页* KV 布局的 attention 内核。**FlashInfer** 是为此而生的可组合、JIT 编译的 attention 引擎；**TensorRT-LLM** 是 NVIDIA 的融合内核 + 量化服务栈（无单一论文；从其公开架构描述）。

**论文（本地位于 `./papers/`）：**
- Ye, Chen, Lai, Lin, Zhang, Wang, Chen, Kasikci, Grover, Krishnamurthy, Ceze — *FlashInfer:
  Efficient and Customizable Attention Engine for LLM Inference Serving*, 2025.
  ArXiv [2501.01005](https://arxiv.org/abs/2501.01005)
  本地：[`papers/ye2025-flashinfer-efficient-and-customizable-attention-engine-for-llm-inference-serving.pdf`](./papers/ye2025-flashinfer-efficient-and-customizable-attention-engine-for-llm-inference-serving.pdf)

> **来源：** [2501.01005](https://arxiv.org/abs/2501.01005) 的摘要，已完整阅读。
> **TensorRT-LLM** 没有单一的 arXiv 论文；本模块从其公开文档描述它，并明确标注为非论文来源。

---

## TL;DR

**FlashInfer**（据摘要）：“一个用于 LLM 服务的可定制且高效的 attention 引擎”，它“使用块稀疏格式与可组合格式来解决 KV cache 存储异构性，以优化内存访问并减少冗余”，提供“一个可定制的 attention 模板，通过即时编译（Just-In-Time，JIT）实现对各种设置的适配”，并包含“一个负载均衡的调度算法……与 CUDAGraph 兼容。”集成进“领先的 LLM 服务框架，如 SGLang、vLLM 和 MLC-Engine。”结果：“token 间延迟降低 29–69%”，“长上下文推理延迟降低 28–30%”，“并行生成的 LLM 服务加速 13–17%。”

**TensorRT-LLM**（NVIDIA）：一个将模型算子融合为优化 CUDA 内核的服务 SDK，实现了在途批处理（连续批处理的对应物）、PagedAttention 式 KV 管理、以及 FP8/INT4 量化。它是 vLLM/SGLang 的闭源邻近（开源但经 NVIDIA 优化）对应物，专门为 NVIDIA GPU 调优。

## 此前的问题

**FlashAttention**（2.4）将 softmax attention 融合为一个驻留 SRAM 的内核 — 但它是为*训练*设计的，那时 KV cache 是一个干净的连续张量。服务则不同：

- **PagedAttention**（5.1）使 KV cache *非连续*（块结构、页表映射）。
- **RadixAttention**（5.2）使其*树结构化*（共享前缀、分叉后缀）。
- **长上下文稀疏 attention**（MSA 3.5、DSA 3.1）使其*块稀疏*（只 attend 部分块）。
- **可变批次形状**（连续批处理、分块预填充、每请求不同序列长度）使内核的输入形状动态化。

FlashAttention 的内核并不原生处理这些布局。服务需要一个能：(a) 从非连续块收集 KV，(b) 处理块稀疏选择，(c) 适配动态形状，(d) 保持 CUDAGraph 兼容（后者需要静态形状 — 与服务的动态性存在张力）的 attention 内核。这就是 FlashInfer 的定位。

## FlashInfer 如何工作（据摘要）

三个具名贡献：

1. **块稀疏 + 可组合格式** — “使用块稀疏格式与可组合格式来解决 KV cache 存储异构性，以优化内存访问并减少冗余。”服务中的 KV cache 不是一个张量；它是一组具有不同关系（共享、私有、稀疏选中）的块。FlashInfer 的格式让内核能高效地收集并 attend 这些块，而无需物化一个密集视图。
2. **可定制 attention 模板 + JIT 编译** — “一个可定制的 attention 模板，通过即时编译（JIT）实现对各种设置的适配。”不同模型有不同的 attention 变体（MHA、GQA、MLA、MSA、滑动窗口等）；FlashInfer 不是为每个变体手写一个内核，而是从模板按需编译正确的内核。这就是它如何在没有内核爆炸的情况下支持第二/三阶段 attention 变体激增的方式。
3. **负载均衡调度 + CUDAGraph 兼容** — “一个负载均衡的调度算法适应用户请求的动态性，同时保持与需要静态配置的 CUDAGraph 的兼容。”CUDAGraph（NVIDIA 的内核启动融合）需要固定形状以获得效率，但服务有动态的请求组合。FlashInfer 的调度器在幕后将输入填充/分桶到静态形状，以便能使用 CUDAGraph — 一种经典的动态性与效率之间的调和。

## TensorRT-LLM（无单一论文 — 从文档描述）

> **来源说明：** TensorRT-LLM 是 NVIDIA 的产品，记录于其 GitHub/文档而非单一的 arXiv 论文。下面的描述来自公开文档，而非论文摘要；请将具体数字视为厂商自述。

TensorRT-LLM 是经 NVIDIA 优化的服务 SDK。其组件镜像开源栈，但被融合且针对 GPU：

- **融合内核**：所有模型算子（attention、FFN/RMSNorm/RoPE/MoE 路由）通过 TensorRT 的图编译器编译为优化的 CUDA/Tensor-Code 内核。这是 FlashInfer 的 JIT 内核的 NVIDIA 等价物，但与完整模型图打包在一起。
- **在途批处理（in-flight batching）**：NVIDIA 对连续批处理（5.3）的称呼 — 每步接纳/驱逐请求。
- **PagedAttention 式 KV 管理**：实现与 vLLM 相同的块结构 KV。
- **FP8 / INT4 / INT8 权重 + KV 量化**：一个主要差异化优势 — TensorRT-LLM 激进地量化（H100 上的 FP8、INT4 AWQ/GPTQ）以在 HBM 中容纳更大模型/更长上下文。量化质量是权衡。
- **插件系统**：自定义算子（例如某实验室的新颖 attention 如 MLA）可作为插件添加。

**vLLM/SGLang 与 TensorRT-LLM**：前者是开源的、框架无关的，并集成 FlashInfer；后者经 NVIDIA 调优，针对 NVIDIA GPU 最大化优化，并率先支持新的 NVIDIA 硬件特性（FP8、Transformer Engine）。许多生产部署用 vLLM/SGLang 获取灵活性，用 TensorRT-LLM 获取峰值 NVIDIA-GPU 吞吐。

## 在课程中的位置

- FlashInfer 是使第五阶段技术（PagedAttention 的分页 KV、RadixAttention 的树 KV、MSA/DSA 的稀疏 KV）真正变快的**内核层**。没有处理非连续/稀疏 KV 的内核，这些内存管理想法在实践中会很慢。
- 它将 **FlashAttention**（2.4）从训练场景（连续 KV）泛化到服务场景（分页/稀疏/动态 KV） — 同样的“把一切融合进一个驻留 SRAM 的内核”哲学，扩展到更杂乱的布局。
- **JIT 模板**方法让第二/三阶段 attention 变体的激增（MHA、GQA、MLA、MSA、KDA、CSA+HCA……）得以被服务而无需逐变体重写内核 — 鉴于架构层演进之快，这至关重要。

## 复现/验证说明

- FlashInfer 的延迟降低在所述基准上可复现；它集成进 vLLM 与 SGLang（可通过内核选择验证）。
- TensorRT-LLM 的性能是 NVIDIA-GPU 特定且厂商自述的；在你的硬件与量化配置上基准测试。
- “内核必须处理非连续 KV”这一点可由构造验证 — PagedAttention（5.1）按设计产生非连续 KV。

## 本仓库中的相关内容

- FlashInfer 所扩展的训练内核：[FlashAttention (2.4)](../../02-architecture-innovations/03-attention-efficiency/)。
- FlashInfer 所服务的分页 KV 布局：[vLLM/PagedAttention (5.1)](../01-vllm-pagedattention/)、
  [SGLang/RadixAttention (5.2)](../02-sglang-radixattention/)。
- 其内核由 FlashInfer 的 JIT 处理的稀疏 attention 变体：[MSA (3.5)](../../03-lab-architectures/05-minimax/)、
  [DSA/CSA+HCA (3.1)](../../03-lab-architectures/02-deepseek/)。
