# 注意力效率 — FlashAttention, MQA, GQA

> **模块 2.4 ⭐** · 两条独立的工作线共同使长上下文 LLM 变得可行：**MQA/GQA** 缩小 KV 缓存（内存），**FlashAttention** 融合注意力算子（带宽）。每个第三阶段模型都同时使用两者。

**论文（本地位于 `./papers/`）：**
- Shazeer — *Fast Transformer Decoding: One Write-Head is All You Need*, 2019. ArXiv
  [1911.02150](https://arxiv.org/abs/1911.02150)  *(MQA)*
- Ainslie, Lee-Thorp, de Jong, Zemlyanskiy, Lebrón, Sanghai — *GQA: Training Generalized
  Multi-Query Transformer Models from Multi-Head Checkpoints*, EMNLP 2023. ArXiv
  [2305.13245](https://arxiv.org/abs/2305.13245)
- Dao, Fu, Ermon, Rudra, Ré — *FlashAttention: Fast and Memory-Efficient Exact Attention with
  IO-Awareness*, NeurIPS 2022. ArXiv [2205.14135](https://arxiv.org/abs/2205.14135)
- Dao — *FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning*, 2023.
  ArXiv [2307.08691](https://arxiv.org/abs/2307.08691)

![示意图](../../assets/svg/attention-efficiency.svg)

---

## 摘要（TL;DR）

两个瓶颈限制了长上下文下的注意力，它们有不同的修复方法：

1. **KV 缓存内存**（解码时）。在第 `t` 步，你为每个头存储 `K_{1:t}, V_{1:t}`。其大小为 `O(T · d_kv · n_heads)`，在长上下文下主导 GPU 内存占用。**MQA**（Shazeer 2019）：所有查询头共享*一个* K/V 头 → 内存缩减 `n_heads` 倍，质量损失很小。**GQA**（Ainslie 2023）：在查询头的*分组*间共享 K/V → 在 MHA 和 MQA 之间插值，**以一小部分内存达到与 MHA 相当的质量**。GQA 是 2023 年后通用的默认选择。

2. **HBM 带宽**（训练与解码）。朴素注意力将 `T×T` 的分数矩阵写入 GPU 主存（HBM）并读回以做 softmax——在 `T=128k` 时，每个头达数十 GB。**FlashAttention**（Dao 2022）将整个 `softmax(QKᵀ)V` 融合进一个算子，从不在 HBM 中物化 `T×T`，使用了**分块**（tiling）和**在线 softmax**（online softmax）。数学相同，结果精确，快 5–10 倍。FA-2（2023）和 FA-3（2024）对其进行了改进。

## 此前的问题

到 2019–2022 年，有两样东西正在崩坏：

- **解码内存。** GPT-2/3 使用完整的 MHA（`n_kv_heads = n_heads`）。在 32 个头、`d_kv=128`、`T=2048` 时，KV 缓存每层约 100 MB——在 2k 上下文下尚可，但它随 `T` 线性增长，因此 128k 上下文意味着每层 6+ GB，每个模型数百 GB。模型放得下；缓存放不下。
- **训练速度。** `T×T` 注意力矩阵的内存为 `O(T²)`，HBM 流量为 `O(T²·d)`。上下文翻倍使成本变为四倍，主要耗费在*内存带宽*（读写 `T×T`）而非 FLOPs 上。GPU 越来越 FLOP 充裕但带宽匮乏，因此注意力受限于带宽，未能充分利用硬件。

## 它达成了什么

### MQA（Shazeer 2019）
- 表明可以在所有查询头间共享一个 K/V 头，质量退化"很小"，且 KV 缓存缩减约 `n_heads` 倍。用于 PaLM、Falcon、StarCoder。
- 症结在于：质量下降是真实的，且当时不清楚如何*获得*一个 MQA 模型而不必从头训练。

### GQA（Ainslie 2023）
- 推广了 MQA：不用 1 个 KV 头，而是用 `n_kv_heads` ∈ `[1, n_heads]`。当 `n_kv_heads=1` 时即为 MQA；当 `n_kv_heads=n_heads` 时即为 MHA。**在两者之间，你能获得大部分内存节省，且几乎无质量损失。**
- 关键之处：表明可以**升级训练**（uptrain）——取一个现有的 MHA 检查点，将其 K/V 头按组平均，然后以原始成本的一小部分继续预训练。这就是 Llama-2-70B 如何廉价地变为 GQA，也是 GQA 瞬间普及的原因。
- **GQA 是默认选择。** Llama-2/3、Mistral、Qwen2、DeepSeek（其 softmax 注意力部分）、Gemma 等都在使用。

### FlashAttention（Dao 2022, 2023）
- 提供了**精确**的注意力（无近似——与朴素方法逐比特相同的结果，除浮点误差外），快 5–10 倍，且内存大幅降低。
- 长上下文时代的 enabling 技术：在 8k–32k+ 上下文上训练变得可负担，在 100k+ 上下文上解码成为可能。
- FA-2（2023）：更好的 GPU 工作划分，相对 FA-1 约 2 倍。FA-3（2024）：FP8 与异步流水线，又约 2 倍。每一代大致将真实世界的注意力吞吐量翻倍。

## 工作原理

### 第 1 部分 — MQA / GQA：共享 K/V 头

回顾（1.0, 1.1）MHA 计算 `n_heads` 个并行注意力，每个都有自己 `d_k` 宽的 `Q_h, K_h, V_h`。所有头的 K 和 V 在解码期间都必须被缓存。

**MQA** 设 `n_kv_heads = 1`。只有一组 `K, V`（仍为 `d_k` 宽）被所有查询头共享。Q 投影不变；你只是在每个头的 `softmax(Q_h Kᵀ)V` 中复用同一组 K/V。

**GQA** 设 `n_kv_heads = G`，其中 `1 ≤ G ≤ n_heads`。`n_heads` 个查询头被分成 `G` 组；同一组内的所有头共享一组 K/V。`G = n_heads` 退化为 MHA；`G = 1` 退化为 MQA。

**内存节省。** 解码期间的 KV 缓存大小为：

```
MHA:  T · d_kv · n_heads
MQA:  T · d_kv · 1          (缩小 n_heads 倍)
GQA:  T · d_kv · n_kv_heads (缩小 n_heads / n_kv_heads 倍)
```

对于一个典型的 Llama-3 配置（`n_heads=32, n_kv_heads=8, d_kv=128, T=128k`），GQA 相对 MHA 将缓存缩减 4 倍——从每层约 16 GB 降到约 4 GB。这就是"放不下"与"放得下"之间的差别。

**为何有效（质量层面）。** 对 MHA 模型的事后分析表明，许多 K/V 头高度冗余——它们关注相似的内容。跨组共享它们损失很小，因为重复头中本来就没多少独特信息。这是在头层面上的同一经验观察，它也激发了 DeepSeek 的 MLA（3.1）在*维度*层面上的做法。

**升级训练（GQA 的技巧）。** 取一个 MHA 检查点。对于每组 `n_heads/G` 个 K/V 头，将它们平均成一个。模型现在是 GQA，但略有退化。以原始 token 预算的约 5% 继续预训练；质量恢复到 ≈ MHA。这就是整个生态如何在不从头重训的情况下将现有 MHA 模型转换为 GQA。

### 第 2 部分 — FlashAttention：分块 + 在线 softmax

朴素算法：

```
S = Q @ K.T            # T×T，写入 HBM
P = softmax(S, mask)   # T×T，从 HBM 读 S，写 P 到 HBM
O = P @ V              # 从 HBM 读 P
```

一个 `T×T` 矩阵的三次 HBM 往返。在 `T=128k`、`d=128` 时，`S` 每头约 16 GB——你甚至放不下它，且读写流量主导了实际耗时。

**FlashAttention 的两个想法：**

1. **分块。** 将 Q, K, V 以足够小的块加载到 SRAM（GPU 的片上缓存，约 20 MB，对比 80 GB HBM）。*在 SRAM 中*计算部分分数 `S_block = Q_block @ K_blockᵀ`。

2. **在线 softmax**（关键技巧）。softmax 为保证数值稳定性需要逐行最大值，但在分块形式下你一次只能看到该行的一部分。在线 softmax 算法为每行维护一个*运行最大值* `m` 和*运行和* `ℓ`，并在新块把最大值推高时*重新缩放*已累积的输出：

   ```
   for each K_block, V_block:
       S_block = Q_block @ K_blockᵀ              # SRAM
       m_new   = max(m_old, rowmax(S_block))
       O       = O * exp(m_old - m_new)          # 重新缩放旧累加器
       P_block = exp(S_block - m_new)            # SRAM
       O       = O + P_block @ V_block           # SRAM
       ℓ       = exp(m_old - m_new)*ℓ + rowsum(P_block)
       m       = m_new
   O = O / ℓ                                     # 最终归一化，写入 HBM
   ```

   完整的 `T×T` 矩阵**从不存在于 HBM 中**——只有块大小的片段驻留在 SRAM。最终输出 `O` 与朴素计算逐比特相同（除浮点舍入外）。

**为何这样更快。** GPU 的 FLOPs 约为内存带宽的 10 倍。朴素注意力受限于带宽（大部分时间在搬运 `T×T`）。FlashAttention 受限于 FLOP（时间花在 SRAM 中计算），这正是硬件擅长的事。HBM 流量从 `O(T²·d)` 降到 `O(T·d²)`，这是一个大的常数因子收益。

**FlashAttention-2（2023）：** 相同算法，更好的*工作划分*——更少的 warp 级空闲周期，在 A100/H100 上更好的占用率。相对 FA-1 约 2 倍。

**FlashAttention-3（2024, H100）：** 使用 FP8（更低精度，2 倍吞吐）与*异步*流水线（利用 H100 的异步拷贝单元，使 softmax 矩阵乘与 `PV` 矩阵乘重叠）。在 H100 上又约 2 倍。

## 架构差异

| 注意力变体 | KV 缓存内存 | 质量 | 采纳度 |
|---|---|---|---|
| MHA（完整） | 1.0× | 最佳 | 遗留（GPT-2/3, BERT） |
| MQA | 1/n_heads × | 小损失 | PaLM, Falcon, StarCoder |
| **GQA** | n_kv/n_heads × | ≈ MHA | **Llama-2/3, Mistral, Qwen2, Gemma, …** |
| （算子）朴素 | — | — | 不要使用 |
| （算子）**FlashAttention-2/3** | — | 精确 | **通用** |

注意 GQA 与 FlashAttention 是**正交**的——GQA 改变的是*数学*（有多少 KV 头），FlashAttention 改变的是*算子*（数学如何被计算）。一个现代模型使用 GQA，*并*通过 FlashAttention 来运行它。它们可组合。

## 为何重要 / 遗产

- **GQA + FlashAttention 是基线。** 每个第三阶段模型都使用这一组合。当模型卡上说"GQA, n_kv_heads=8, FlashAttention-2"时，指的就是本模块。
- **长上下文成为可能。** FlashAttention 之前，8k 上下文很痛苦；之后，128k 已是常规。2024–2025 年的 1M 上下文宣称（Qwen、MiniMax、GLM-4.5）建立在这一基础之上，再加上 RoPE/YaRN（2.3），以及在最激进的情形下加上 MLA（3.1）。
- **"精确但 IO 感知"的哲学。** FlashAttention 更大的思想贡献在于它证明：你可以*无需任何近似*获得*大*幅加速，只需尊重内存层次结构。这激发了一波"融合算子"工作（FlashDecoding、FlashAttention-3、融合 RMSNorm、融合 RoPE 等），如今已是标准实践。
- **冗余观察的泛化。** MQA/GQA 之所以有效，是因为 K/V 头是冗余的。MLA（3.1, DeepSeek-V2）更进一步：K/V *维度*也是冗余的，因此用低秩投影压缩它们。从 MHA → MQA → GQA → MLA 的主线是"KV 缓存被过度参数化了；找到冗余并加以利用"。

## 复现说明

- GQA 质量匹配 MHA 的结果在 Llama 规模的消融中可复现；升级训练协议（平均 K/V 头，继续预训练约 5%）是标准配方且可靠。
- FlashAttention 的加速在 A100/H100 上可复现；*精确性*可验证（将输出与朴素注意力比较，它们在 FP 舍入范围内一致）。FA-2/3 的数值与硬件相关。
- MQA 的"小质量损失"依赖任务且大于 GQA 的损失——这就是为什么尽管 MQA 更早出现，GQA 仍取代了它。

## 图示

- [`attention-efficiency.svg`](../../assets/svg/attention-efficiency.svg) — MHA/MQA/GQA 头共享 + FlashAttention 分块示意图。

## 本仓库中的相关内容

- 被优化的注意力：[Attention Is All You Need (1.1)](../../01-foundations/01-attention-is-all-you-need/)。
- KV 缓存的概念：[Transformer anatomy (1.0)](../../01-foundations/02-transformer-anatomy/)。
- 这一切的走向——KV 压缩的下一步：[DeepSeek MLA (3.1)](../../03-lab-architectures/02-deepseek/)。
