# Glossary & Cross-Cutting Terms

Quick reference for the abbreviations and jargon used across modules. Each entry points to the
module where the term is defined in depth.

## A

- **Agent Swarm** — Kimi K2.5's self-directed parallel agent orchestration framework; decomposes
  tasks into heterogeneous sub-problems run concurrently. → [3.7](../03-lab-architectures/07-moonshot/)
- **ALiBi** — Attention with Linear Biases. Position encoding via a distance-proportional bias
  added to attention logits; clean length extrapolation. Lost adoption to RoPE+YaRN. → [2.3](../02-architecture-innovations/01-positional-encoding/)
- **Attention Residuals (AttnRes)** — Kimi K3's depth-axis replacement for the single residual
  stream: each layer uses a learned pseudo-query to attention-weight the embedding and preceding
  layer outputs. Block AttnRes (8 blocks × 12 layers) cuts memory from `O(Ld)` to `O(Nd)`.
  → [3.7](../03-lab-architectures/07-moonshot/)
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

- **CED** — Causal Encoder–Decoder (DeepSeek-V4.1-Flash). The lower 20 of 40 layers form a causal
  encoder; decoder global KV is projected from the encoder's final hidden state, so prefill runs
  only half the layers (8B active vs 16B during decode). → [3.1](../03-lab-architectures/02-deepseek/)
- **Chinchilla** — (1) the 70B model; (2) the compute-optimal scaling law (~20 tokens/param). → [3.2](../03-lab-architectures/01-google/), [4.1](../04-training-and-alignment/01-scaling-laws/)
- **CLM** — Causal Language Modeling. Predict next token; the GPT/decoder-only objective. → [1.3](../01-foundations/04-gpt-family/)
- **CoT** — Chain-of-Thought. Prompting with step-by-step reasoning examples. → [4.4](../04-training-and-alignment/04-reasoning/)
- **Constitutional AI** — alignment via AI feedback against a written constitution. → [4.3](../04-training-and-alignment/03-alignment/)
- **Continuous batching** — (a.k.a. iteration-level / in-flight batching) admit/evict requests
  every decode step rather than waiting for a batch to finish; keeps the GPU saturated. → [5.1](../05-inference-and-serving/01-vllm-pagedattention/), [5.3](../05-inference-and-serving/03-scheduling-chunked-prefill/)
- **CSA / HCA** — Compressed Sparse Attention / Heavily Compressed Attention. The two
  efficient-attention mechanisms DeepSeek-V4 combines in a hybrid for 1M-token context. Per the
  abstract, the exact mechanisms are not defined there. → [3.1](../03-lab-architectures/02-deepseek/)
- **CSA2** — Compressed Sparse Attention 2 (DeepSeek-V4.1-Flash). Adds **cross-layer KV and index
  reuse** to CSA: layers run in Full / Reindex / Reuse modes, and a hierarchical sparse indexer
  restricts deeper indexers to a candidate pool. Global KV: 890 B/token. → [3.1](../03-lab-architectures/02-deepseek/)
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

## E

- **Engram** — DeepSeek-V4.1-Flash's "sparsely accessed conditional memory": **196B** parameters
  in a lookup-style memory axis alongside the 552B backbone. The paper names it but does not
  detail the lookup/gating mechanism in the abstract. → [3.1](../03-lab-architectures/02-deepseek/)

## F

- **FFN** — Feed-Forward Network. The per-position MLP sublayer (where params/knowledge live). → [1.0](../01-foundations/02-transformer-anatomy/)
- **FP4 KV cache** — storing the main KV cache in 4-bit floating point (DeepSeek-V4.1-Flash;
  MiniMax-M4 uses block-scaled FP4 for routed experts and the indexer). One of the
  capacity-reduction axes behind the 2026 long-context designs. → [3.1](../03-lab-architectures/02-deepseek/), [3.5](../03-lab-architectures/05-minimax/)
- **Forge** — MiniMax-M4's post-training infrastructure: million-token multi-turn rollouts,
  28 domain experts, in-place prefill/decode hot-switching, Fast MegaEngine long-tail decoding,
  and delta-based expert hot-switching. → [3.5](../03-lab-architectures/05-minimax/)
- **FlashAttention** — IO-aware fused attention kernel; never materializes T×T in HBM. → [2.4](../02-architecture-innovations/03-attention-efficiency/)
- **Hardware-aware prefix scheduler** — DSpark's verification-length selector. Formulates
  per-request verification length as a global throughput-maximization
  `Θ = τ · SPS(B)` (expected accepts × profiled engine steps-per-second), solved greedily by
  sorting draft tokens by cumulative survival probability `∏ c_i`. In production it runs
  *asynchronously* (truncation length `K` approximated from two-steps-prior confidence) to stay
  compatible with CUDA-graph replay / Zero-Overhead Scheduling while remaining lossless.
  → [5.4](../05-inference-and-serving/04-speculative-decoding/)

## G

- **Gated DeltaNet** — a gated linear-attention / delta-rule family used by Qwen4 for 30 of its
  40 layers (32 V heads, 16 QK heads, head dim 128). Keeps a recurrent state instead of a growing
  KV cache. → [3.3](../03-lab-architectures/04-qwen/)
- **Gated DSA** — Gated DeepSeek Sparse Attention. Kimi K3.1 Pro's replacement for K3's dense
  Gated MLA global layers: 32 index heads, head dim 128, Top-K 2048. Another 2026 adoption of
  DeepSeek's sparse-attention line. → [3.7](../03-lab-architectures/07-moonshot/)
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
- **MoonViT-V2** — Kimi K3's native-vision encoder: 27-layer, ~0.4B ViT trained **from scratch
  with next-token prediction** (no SigLIP init), 2×2 pixel shuffle, shared image/video params,
  up to 3584×3584 inputs. → [3.7](../03-lab-architectures/07-moonshot/)
- **MQA** — Multi-Query Attention. All Q heads share ONE K/V head. → [2.4](../02-architecture-innovations/03-attention-efficiency/)
- **MSA** — MiniMax Sparse Attention (MiniMax-M3). Blockwise sparse attention on top of GQA: an
  Index Branch scores/selects top-k KV blocks per GQA group; a Main Branch attends exactly to
  the selected blocks. 28.4× compute reduction at 1M context. → [3.5](../03-lab-architectures/05-minimax/)
- **MSA2** — MiniMax Sparse Attention 2 (MiniMax-M4). Keeps the two-branch design but adds
  shared-KV MQA (128 Q : 1 KV, one 256-d vector/layer), 16-token blocks (`k=128`, 2,048-token
  budget), a compressed 16-head indexer, and 2-layer indexer lookahead. → [3.5](../03-lab-architectures/05-minimax/)
- **MFlashKV** — MiniMax-M4's SSD-backed KV store: cold histories live on local/remote SSD, HBM
  keeps indices/pinned blocks/cache, and GPU-driven async I/O overlaps reads with compute.
  → [3.5](../03-lab-architectures/05-minimax/)
- **MOPD** — Multi-Teacher On-Policy Distillation (MiniMax-M4). The student samples on-policy
  trajectories; each domain expert scores the same tokens; the clipped expert–student log-prob
  gap is the token-level advantage. Consolidates 28 RL experts into one model. → [3.5](../03-lab-architectures/05-minimax/)
- **MSynth** — MiniMax-M4's automated RL task synthesis: standardized `(Query, World, Verifier)`
  tasks in Harbor format, plus a Mill `Author → Solver → Reviewer` refinement loop. → [3.5](../03-lab-architectures/05-minimax/)
- **MTP** — Multi-Token Prediction. Predict D+1 tokens ahead per position; richer training signal
  + speculative-decoding head. → [3.1](../03-lab-architectures/02-deepseek/)
- **Muon** — an optimizer (beyond AdamW) adopted by DeepSeek-V4 (and, as MuonClip, by Kimi K2)
  for faster convergence and training stability at frontier scale. → [3.1](../03-lab-architectures/02-deepseek/), [3.7](../03-lab-architectures/07-moonshot/)
- **MuonClip** — Kimi K2's optimizer: Muon + "QK-clip" technique to address training instability
  (attention-logit divergence). Per the abstract, K2 trained 15.5T tokens with "zero loss spike." → [3.7](../03-lab-architectures/07-moonshot/)

## N

- **n-gram embedding** — Qwen4 injects **10,000,000 bigrams/trigrams at layer 2** as a **20B**
  parameter lookup table, claiming quality gains "without extra compute or accelerator memory
  overhead." → [3.3](../03-lab-architectures/04-qwen/)
- **NTP** — Next-Token Prediction. = CLM. → [1.3](../01-foundations/04-gpt-family/)

## P

- **PagedAttention** — vLLM's KV-cache memory management: store the cache in non-contiguous
  fixed-size blocks (pages) mapped per request via a page table (OS paging analogy). Eliminates
  fragmentation + enables zero-copy prefix sharing. → [5.1](../05-inference-and-serving/01-vllm-pagedattention/)
- **Per-Head Muon** — Kimi K3's Muon variant: orthogonalize each attention head's Q/K/V momentum
  block separately instead of the full projection, equalizing update scale across heads.
  → [3.7](../03-lab-architectures/07-moonshot/)
- **PPO** — Proximal Policy Optimization. The RL method in RLHF; needs a critic. → [4.3](../04-training-and-alignment/03-alignment/)
- **Pre-LN** — normalize BEFORE the sublayer; clean residual path; stable at depth. Universal. → [2.1](../02-architecture-innovations/02-normalization/)
- **Prefill / Decode** — the two LLM inference phases. Prefill processes the whole prompt
  (compute-bound); decode generates one token per step (memory-bound). The asymmetry drives the
  scheduling techniques in 5.3. → [5.3](../05-inference-and-serving/03-scheduling-chunked-prefill/)

## Q

- **Quantile Balancing (QB)** — Kimi K3's auxiliary-loss-free MoE balancing: set each expert's
  routing bias from the `1−k/n` quantile of its score margins, estimated from a global histogram
  with one all-reduce. Scales to 896 experts / 16 active. → [3.7](../03-lab-architectures/07-moonshot/)
- **Qwen Sparse Attention** — Qwen4's sparse-attention layer: 16 Q heads, 2 KV heads, head dim
  256, RoPE dim 64; an MQA indexer (4 Q heads, 1 shared K head, dim 128) selects a budget of
  **512 blocks or 2,048 tokens**. Used in 10 of Qwen4's 40 layers. → [3.3](../03-lab-architectures/04-qwen/)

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
- **SiTU-GLU** — Sigmoid Tanh Unit GLU (Kimi K3): apply `β·tanh(x/β)` soft-caps to both the
  Swish gate and the up branch, bounding activations while preserving SwiGLU's near-origin
  response. K3 uses `β1=4` (gate), `β2=25` (up). → [3.7](../03-lab-architectures/07-moonshot/)
- **Stable LatentMoE** — Kimi K3's MoE: routed experts operate in a 3,584-d latent space (half
  model width), 2 shared experts stay full-width, with RMSNorm before up-projection, SiTU-GLU,
  and Quantile Balancing at 16-of-896 routing. → [3.7](../03-lab-architectures/07-moonshot/)
- **SWA Bounded Replay** — DeepSeek-V4.1-Flash's fallback for missing sliding-window KV: replay
  only the last `n_win` tokens (not `L × n_win`) and accept an approximate SWA state. Lets SWA KV
  leave the persistent cache, cutting persistent KV to ~1/8 of V4-Flash. → [3.1](../03-lab-architectures/02-deepseek/)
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
