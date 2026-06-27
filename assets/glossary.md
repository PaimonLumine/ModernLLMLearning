# Glossary & Cross-Cutting Terms

Quick reference for the abbreviations and jargon used across modules. Each entry points to the
module where the term is defined in depth.

## A

- **Agent Swarm** — Kimi K2.5's self-directed parallel agent orchestration framework; decomposes
  tasks into heterogeneous sub-problems run concurrently. → [3.7](../03-lab-architectures/07-moonshot/)
- **ALiBi** — Attention with Linear Biases. Position encoding via a distance-proportional bias
  added to attention logits; clean length extrapolation. Lost adoption to RoPE+YaRN. → [2.3](../02-architecture-innovations/01-positional-encoding/)
- **Alignment** — post-training to make a base model follow instructions / refuse harm.
  Methods: RLHF, Constitutional AI, DPO. → [4.3](../04-training-and-alignment/03-alignment/)
- **ARC** — Agentic, Reasoning, Coding. GLM-4.5's framing of its three focus capabilities. → [3.6](../03-lab-architectures/06-glm/)
- **Autoregressive blank filling** — GLM's original pretraining objective (mask spans, generate
  them autoregressively with bidirectional context). Historical; GLM flagship now uses CLM. → [3.6](../03-lab-architectures/06-glm/)

## B

- **BPE** — Byte-Pair Encoding. The standard subword tokenization (iteratively merge most
  frequent byte pairs). → [4.2](../04-training-and-alignment/02-pretraining/)
- **BERT** — encoder-only / bidirectional / MLM branch. → [1.2](../01-foundations/03-bert/)

## C

- **Chinchilla** — (1) the 70B model; (2) the compute-optimal scaling law (~20 tokens/param). → [3.2](../03-lab-architectures/01-google/), [4.1](../04-training-and-alignment/01-scaling-laws/)
- **CLM** — Causal Language Modeling. Predict next token; the GPT/decoder-only objective. → [1.3](../01-foundations/04-gpt-family/)
- **CoT** — Chain-of-Thought. Prompting with step-by-step reasoning examples. → [4.4](../04-training-and-alignment/04-reasoning/)
- **Constitutional AI** — alignment via AI feedback against a written constitution. → [4.3](../04-training-and-alignment/03-alignment/)
- **Continuous batching** — (a.k.a. iteration-level / in-flight batching) admit/evict requests
  every decode step rather than waiting for a batch to finish; keeps the GPU saturated. → [5.1](../05-inference-and-serving/01-vllm-pagedattention/), [5.3](../05-inference-and-serving/03-scheduling-chunked-prefill/)
- **CSA / HCA** — Compressed Sparse Attention / Heavily Compressed Attention. The two
  efficient-attention mechanisms DeepSeek-V4 combines in a hybrid for 1M-token context. Per the
  abstract, the exact mechanisms are not defined there. → [3.1](../03-lab-architectures/02-deepseek/)
- **Chunked prefill** — split a prefill request into equal-sized chunks so decodes can
  "piggyback" on the compute-saturated prefill batch (SARATHI). → [5.3](../05-inference-and-serving/03-scheduling-chunked-prefill/)

## D

- **DeepNorm** — post-LN variant with residual scaling α + matched init; stable at 1000+ layers. → [2.1](../02-architecture-innovations/02-normalization/)
- **DSA** — DeepSeek Sparse Attention (DeepSeek-V3.2). A sparse attention that reduces
  *computational* complexity in long-context scenarios (complementary to MLA's *memory*-axis
  compression). Per the abstract, the exact sparsity pattern is not specified there. → [3.1](../03-lab-architectures/02-deepseek/)
- **DSpark** — DeepSeek's production speculative-decoding drafter (Cheng et al., 2026). A
  *serving-system* component (not a base model): a **semi-autoregressive** drafter (parallel
  backbone + lightweight Markov/RNN sequential head) plus **confidence-scheduled verification**
  (calibrated confidence head + hardware-aware prefix scheduler). Co-deployed with the DeepSeek-V4
  (preview) base models; supersedes the MTP-1 serving baseline; 60–85% per-user speedup under live
  traffic. Not arXiv-listed (PDF-sourced). → [5.4](../05-inference-and-serving/04-speculative-decoding/), [3.1](../03-lab-architectures/02-deepseek/)
- **DPO** — Direct Preference Optimization. Train policy directly on preferences via closed-form
  RLHF solution; no reward model, no PPO. → [4.3](../04-training-and-alignment/03-alignment/)
- **DUS** — Depth-Up-Scaling. Insert new layers into a pretrained model, continue pretraining. → [3.4](../03-lab-architectures/03-nvidia/)

## F

- **FFN** — Feed-Forward Network. The per-position MLP sublayer (where params/knowledge live). → [1.0](../01-foundations/02-transformer-anatomy/)
- **FlashAttention** — IO-aware fused attention kernel; never materializes T×T in HBM. → [2.4](../02-architecture-innovations/03-attention-efficiency/)
- **Hardware-aware prefix scheduler** — DSpark's verification-length selector. Formulates
  per-request verification length as a global throughput-maximization
  `Θ = τ · SPS(B)` (expected accepts × profiled engine steps-per-second), solved greedily by
  sorting draft tokens by cumulative survival probability `∏ c_i`. In production it runs
  *asynchronously* (truncation length `K` approximated from two-steps-prior confidence) to stay
  compatible with CUDA-graph replay / Zero-Overhead Scheduling while remaining lossless.
  → [5.4](../05-inference-and-serving/04-speculative-decoding/)

## G

- **GLU** — Gated Linear Unit. `(xW₁ ⊙ σ(xW₂))` — learned data-dependent gate. SwiGLU = GLU
  with silu. → [2.2](../02-architecture-innovations/04-activation-functions/)
- **GQA** — Grouped-Query Attention. K/V heads shared across groups of Q heads; interpolates
  MHA↔MQA. Universal 2023+ default. → [2.4](../02-architecture-innovations/03-attention-efficiency/)
- **GRPO** — Group Relative Policy Optimization. PPO without a critic (group-relative baseline);
  the R1 RL method. → [4.4](../04-training-and-alignment/04-reasoning/)

## K

- **KDA** — Kimi Delta Attention. A linear-attention module extending Gated DeltaNet with
  finer-grained gating; hybridized with MLA in Kimi Linear. Per the abstract, claims to
  *outperform* full attention under fair comparison. → [3.7](../03-lab-architectures/07-moonshot/)
- **KV cache** — decode-time cache of K, V for all past tokens; the long-context memory cost. → [1.0](../01-foundations/02-transformer-anatomy/), [2.4](../02-architecture-innovations/03-attention-efficiency/)

## L

- **LayerNorm** — normalize per-token over feature dim using μ and σ². → [2.1](../02-architecture-innovations/02-normalization/)
- **Lightning Attention** — MiniMax's hardware-efficient linear-attention kernel. → [3.5](../03-lab-architectures/05-minimax/)
## M

- **Mamba** — selective state-space model; input-dependent recurrence, O(T) compute. → [2.6](../02-architecture-innovations/06-alternative-architectures/)
- **MLA** — Multi-head Latent Attention (DeepSeek-V2). Cache a tiny low-rank KV latent; ~10–20×
  KV-cache cut. The biggest 2024 attention change. → [3.1](../03-lab-architectures/02-deepseek/)
- **MLM** — Masked Language Modeling. BERT's objective. → [1.2](../01-foundations/03-bert/)
- **mHC** — Manifold-Constrained Hyper-Connections (DeepSeek-V4). Enhances conventional residual
  connections; per the abstract, a learned multi-layer skip-connection variant with a manifold
  constraint. → [3.1](../03-lab-architectures/02-deepseek/)
- **MoE** — Mixture of Experts. Router sends each token to top-k of N FFN experts; scale params
  without scaling FLOPs. → [2.5](../02-architecture-innovations/05-mixture-of-experts/)
- **MQA** — Multi-Query Attention. All Q heads share ONE K/V head. → [2.4](../02-architecture-innovations/03-attention-efficiency/)
- **MSA** — MiniMax Sparse Attention (MiniMax-M3). Blockwise sparse attention on top of GQA: an
  Index Branch scores/selects top-k KV blocks per GQA group; a Main Branch attends exactly to
  the selected blocks. 28.4× compute reduction at 1M context. → [3.5](../03-lab-architectures/05-minimax/)
- **MTP** — Multi-Token Prediction. Predict D+1 tokens ahead per position; richer training signal
  + speculative-decoding head. → [3.1](../03-lab-architectures/02-deepseek/)
- **Muon** — an optimizer (beyond AdamW) adopted by DeepSeek-V4 (and, as MuonClip, by Kimi K2)
  for faster convergence and training stability at frontier scale. → [3.1](../03-lab-architectures/02-deepseek/), [3.7](../03-lab-architectures/07-moonshot/)
- **MuonClip** — Kimi K2's optimizer: Muon + "QK-clip" technique to address training instability
  (attention-logit divergence). Per the abstract, K2 trained 15.5T tokens with "zero loss spike." → [3.7](../03-lab-architectures/07-moonshot/)

## N

- **NTP** — Next-Token Prediction. = CLM. → [1.3](../01-foundations/04-gpt-family/)

## P

- **PagedAttention** — vLLM's KV-cache memory management: store the cache in non-contiguous
  fixed-size blocks (pages) mapped per request via a page table (OS paging analogy). Eliminates
  fragmentation + enables zero-copy prefix sharing. → [5.1](../05-inference-and-serving/01-vllm-pagedattention/)
- **PPO** — Proximal Policy Optimization. The RL method in RLHF; needs a critic. → [4.3](../04-training-and-alignment/03-alignment/)
- **Pre-LN** — normalize BEFORE the sublayer; clean residual path; stable at depth. Universal. → [2.1](../02-architecture-innovations/02-normalization/)
- **Prefill / Decode** — the two LLM inference phases. Prefill processes the whole prompt
  (compute-bound); decode generates one token per step (memory-bound). The asymmetry drives the
  scheduling techniques in 5.3. → [5.3](../05-inference-and-serving/03-scheduling-chunked-prefill/)

## R

- **RadixAttention** — SGLang's KV-cache reuse: organize the cache as a radix tree of shared
  prefixes; requests with common prefixes reuse cached KV instead of recomputing. → [5.2](../05-inference-and-serving/02-sglang-radixattention/)
- **RLAIF** — RL from AI Feedback (Constitutional AI's preference-data source). → [4.3](../04-training-and-alignment/03-alignment/)
- **RLHF** — RL from Human Feedback. SFT → reward model → PPO. The ChatGPT recipe. → [4.3](../04-training-and-alignment/03-alignment/)
- **RMSNorm** — LayerNorm without the mean-subtraction; faster, same quality. Universal. → [2.1](../02-architecture-innovations/02-normalization/)
- **RoPE** — Rotary Position Embedding. Rotate Q, K by position; relative position emerges from
  inner product. Universal PE. → [2.3](../02-architecture-innovations/01-positional-encoding/)

## S

- **Shared expert** — always-on MoE expert for common knowledge; routed experts specialize. → [2.5](../02-architecture-innovations/05-mixture-of-experts/)
- **silu / Swish** — `x·σ(x)`; the activation in SwiGLU. → [2.2](../02-architecture-innovations/04-activation-functions/)
- **Semi-autoregressive generation** — DSpark's drafter design: a heavy **parallel backbone**
  produces all γ draft logits in one pass (draft latency ≈ independent of block size), then a
  *lightweight sequential head* (Markov or RNN) injects intra-block dependency to stop the
  "suffix decay" of pure parallel drafters. Combines parallel capacity (deep network, high
  position-1 accuracy) with autoregressive suffix coherence. → [5.4](../05-inference-and-serving/04-speculative-decoding/)
- **Speculative decoding** — predict k future tokens with a cheap draft (separate model, extra
  heads like Medusa, feature-level like EAGLE, or semi-autoregressive like DSpark), verify all k
  in one forward pass of the full model; accept the longest correct prefix. Lossless if done via
  rejection sampling. 2.2–3.6× speedup (Medusa/EAGLE); DSpark adds load-aware verification for
  production high-concurrency serving. → [5.4](../05-inference-and-serving/04-speculative-decoding/)
- **STS** — Sequential Temperature Scaling (DSpark). Post-hoc calibration of the confidence head:
  on a held-out set, calibrate the cumulative survival product `∏_{i≤k} c_i` left-to-right with a
  per-position 1D temperature grid search (order-preserving), reducing ECE from ~3–8% to ~1% so
  the scheduler's expected-acceptance estimates are accurate in absolute magnitude.
  → [5.4](../05-inference-and-serving/04-speculative-decoding/)
- **SSM** — State-Space Model. Recurrent `h_t = A·h_{t-1} + B·x_t`; Mamba makes A, B
  input-dependent (selective). → [2.6](../02-architecture-innovations/06-alternative-architectures/)
- **SwiGLU** — `(silu(xW_up) ⊙ xW_gate)·W_down`; the universal 2022+ FFN activation. → [2.2](../02-architecture-innovations/04-activation-functions/)

## T

- **TensorRT-LLM** — NVIDIA's serving SDK: fused kernels + in-flight batching + FP8/INT4
  quantization. No single arXiv paper (described from documentation). → [5.5](../05-inference-and-serving/05-attention-kernels/)
- **Thinking mode / Thinking budget** — Qwen3's unified design: one model supports both a
  "thinking" mode (long multi-step reasoning trace) and a "non-thinking" mode (direct response),
  switchable per query; the **thinking budget** lets the user allocate reasoning compute
  adaptively. Same pattern (hybrid reasoning) in GLM-4.5 and Llama-Nemotron. → [3.3](../03-lab-architectures/04-qwen/)
- **TTFT / TPOT** — Time To First Token (prefill latency) / Time Per Output Token (decode
  latency). The two serving SLO metrics; disaggregation (DistServe) co-optimizes them separately. → [5.3](../05-inference-and-serving/03-scheduling-chunked-prefill/)

- **Thinking mode / Thinking budget** — Qwen3's unified design: one model supports both a
  "thinking" mode (long multi-step reasoning trace) and a "non-thinking" mode (direct response),
  switchable per query; the **thinking budget** lets the user allocate reasoning compute
  adaptively. Same pattern (hybrid reasoning) in GLM-4.5 and Llama-Nemotron. → [3.3](../03-lab-architectures/04-qwen/)

## Y

- **YaRN** — RoPE frequency-interpolation extension for long context. → [2.3](../02-architecture-innovations/01-positional-encoding/)

## Numbers / sizes (typical modern model)

- `d_model` = hidden dim (e.g. 4096–12288)
- `d_kv` = per-head key/value dim (e.g. 128)
- `d_ff` = FFN inner dim (≈ 2.67·d_model for SwiGLU, 4·d_model for ReLU)
- `n_heads` = query attention heads; `n_kv_heads` = K/V heads (= n_heads for MHA, < for GQA, 1 for MQA)
- `n_layers` = transformer blocks (32–120)
- `d_c` = MLA's compressed KV latent dim (≪ n_kv·d_kv)
- `N` = total params; `D` = training tokens; `C = 6·N·D` = training FLOPs
