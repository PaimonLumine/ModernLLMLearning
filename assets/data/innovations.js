/* Generated from innovations.json by assets/build_innovations.py. */
window.MLLM_DATA = {
  "meta": {
    "title": {
      "en": "Modern LLM Learning",
      "zh": "现代大模型学习"
    },
    "tagline": {
      "en": "A paper-first, diagram-deep atlas of how modern LLMs are built.",
      "zh": "一张以论文为先、以图解为深度的现代大模型构建地图。"
    },
    "updated": "2026-12",
    "papers": 61,
    "modules": 27,
    "labs": 7
  },
  "labs": [
    {
      "id": "google",
      "name": "Google",
      "color": "#60a5fa",
      "years": "2017–2023",
      "desc": {
        "en": "The origin lab: Transformer, T5/BERT, PaLM, Chinchilla, Gemini.",
        "zh": "起源实验室：Transformer、T5/BERT、PaLM、Chinchilla、Gemini。"
      },
      "models": [
        "transformer",
        "palm",
        "chinchilla",
        "gemini"
      ]
    },
    {
      "id": "deepseek",
      "name": "DeepSeek",
      "color": "#fb923c",
      "years": "2024–2026",
      "desc": {
        "en": "MLA, aux-loss-free MoE, GRPO, DSA, CSA/HCA, CED/CSA2 — the most-copied line.",
        "zh": "MLA、无辅助损失 MoE、GRPO、DSA、CSA/HCA、CED/CSA2——被复制最多的路线。"
      },
      "models": [
        "deepseek-v2",
        "deepseek-v3",
        "deepseek-r1",
        "deepseek-v32",
        "deepseek-v4",
        "deepseek-v41"
      ]
    },
    {
      "id": "qwen",
      "name": "Qwen",
      "color": "#34d399",
      "years": "2023–2026",
      "desc": {
        "en": "The consensus-stack reference, then a 2026 divergence into linear + sparse hybrid attention.",
        "zh": "共识技术栈的参照，随后在 2026 年分化为线性 + 稀疏混合注意力。"
      },
      "models": [
        "qwen3",
        "qwen4"
      ]
    },
    {
      "id": "nvidia",
      "name": "NVIDIA",
      "color": "#a78bfa",
      "years": "2024–2025",
      "desc": {
        "en": "Synthetic-data alignment, Mamba-Transformer hybrids, efficient reasoning.",
        "zh": "合成数据对齐、Mamba-Transformer 混合、高效推理。"
      },
      "models": [
        "nemotron4",
        "nemotron-h",
        "llama-nemotron"
      ]
    },
    {
      "id": "minimax",
      "name": "MiniMax",
      "color": "#fbbf24",
      "years": "2025–2026",
      "desc": {
        "en": "Lightning Attention → MSA → MSA2 + MFlashKV: three efficient-attention bets.",
        "zh": "闪电注意力 → MSA → MSA2 + MFlashKV：三次高效注意力押注。"
      },
      "models": [
        "minimax-01",
        "minimax-m3",
        "minimax-m4"
      ]
    },
    {
      "id": "glm",
      "name": "GLM",
      "color": "#818cf8",
      "years": "2021–2026",
      "desc": {
        "en": "Blank-filling origins, hybrid reasoning, then DSA adoption + async RL.",
        "zh": "填空式起源、混合推理，随后采纳 DSA + 异步 RL。"
      },
      "models": [
        "glm45",
        "glm5"
      ]
    },
    {
      "id": "moonshot",
      "name": "Moonshot / Kimi",
      "color": "#f472b6",
      "years": "2025–2026",
      "desc": {
        "en": "RL scaling, MuonClip, KDA, Agent Swarm, then K3's AttnRes + Stable LatentMoE.",
        "zh": "RL 扩展、MuonClip、KDA、Agent Swarm，再到 K3 的 AttnRes + Stable LatentMoE。"
      },
      "models": [
        "kimi-k15",
        "kimi-k2",
        "kimi-linear",
        "kimi-k25",
        "kimi-k3",
        "kimi-k31"
      ]
    }
  ],
  "modules": [
    {
      "id": "1.0",
      "phase": 1,
      "title": "Transformer Anatomy",
      "path": "01-foundations/02-transformer-anatomy",
      "desc": {
        "en": "The reference block: residual stream, KV cache, pre-LN.",
        "zh": "参考模块：残差流、KV 缓存、pre-LN。"
      }
    },
    {
      "id": "1.1",
      "phase": 1,
      "title": "Attention Is All You Need",
      "path": "01-foundations/01-attention-is-all-you-need",
      "desc": {
        "en": "Scaled dot-product attention, multi-head attention, sinusoidal PE.",
        "zh": "缩放点积注意力、多头注意力、正弦位置编码。"
      }
    },
    {
      "id": "1.2",
      "phase": 1,
      "title": "BERT",
      "path": "01-foundations/03-bert",
      "desc": {
        "en": "Encoder-only + masked language modeling; the understanding branch.",
        "zh": "仅编码器 + 掩码语言建模；理解分支。"
      }
    },
    {
      "id": "1.3",
      "phase": 1,
      "title": "GPT family",
      "path": "01-foundations/04-gpt-family",
      "desc": {
        "en": "Decoder-only + next-token prediction; the winning shape.",
        "zh": "仅解码器 + 下一 token 预测；胜出的形态。"
      }
    },
    {
      "id": "1.4",
      "phase": 1,
      "title": "T5",
      "path": "01-foundations/05-t5",
      "desc": {
        "en": "Text-to-text and span corruption; the encoder-decoder alternative.",
        "zh": "文本到文本与 span corruption；编码器–解码器替代方案。"
      }
    },
    {
      "id": "2.1",
      "phase": 2,
      "title": "Normalization",
      "path": "02-architecture-innovations/02-normalization",
      "desc": {
        "en": "LayerNorm → Pre-LN → RMSNorm → DeepNorm.",
        "zh": "LayerNorm → Pre-LN → RMSNorm → DeepNorm。"
      }
    },
    {
      "id": "2.2",
      "phase": 2,
      "title": "SwiGLU",
      "path": "02-architecture-innovations/04-activation-functions",
      "desc": {
        "en": "Learned data-dependent FFN gating; universal after PaLM.",
        "zh": "学习得到的数据相关 FFN 门控；PaLM 后成为通用做法。"
      }
    },
    {
      "id": "2.3",
      "phase": 2,
      "title": "RoPE & ALiBi",
      "path": "02-architecture-innovations/01-positional-encoding",
      "desc": {
        "en": "Rotary position embedding and linear-bias extrapolation.",
        "zh": "旋转位置编码与线性偏置外推。"
      }
    },
    {
      "id": "2.4",
      "phase": 2,
      "title": "GQA + FlashAttention",
      "path": "02-architecture-innovations/03-attention-efficiency",
      "desc": {
        "en": "Share K/V heads and fuse the attention kernel.",
        "zh": "共享 K/V 头并融合注意力内核。"
      }
    },
    {
      "id": "2.5",
      "phase": 2,
      "title": "Mixture of Experts",
      "path": "02-architecture-innovations/05-mixture-of-experts",
      "desc": {
        "en": "Scale parameters without scaling per-token FLOPs.",
        "zh": "扩展参数而不扩展每 token FLOPs。"
      }
    },
    {
      "id": "2.6",
      "phase": 2,
      "title": "Mamba / SSMs",
      "path": "02-architecture-innovations/06-alternative-architectures",
      "desc": {
        "en": "Selective state-space models and linear-time sequence mixing.",
        "zh": "选择性状态空间模型与线性时间序列混合。"
      }
    },
    {
      "id": "3.1",
      "phase": 3,
      "title": "DeepSeek",
      "path": "03-lab-architectures/02-deepseek",
      "desc": {
        "en": "MLA, MoE+MTP, GRPO, DSA, CSA/HCA, CED/CSA2.",
        "zh": "MLA、MoE+MTP、GRPO、DSA、CSA/HCA、CED/CSA2。"
      }
    },
    {
      "id": "3.2",
      "phase": 3,
      "title": "Google",
      "path": "03-lab-architectures/01-google",
      "desc": {
        "en": "PaLM, Chinchilla, Gemini: scale, scaling laws, native multimodality.",
        "zh": "PaLM、Chinchilla、Gemini：规模、缩放律、原生多模态。"
      }
    },
    {
      "id": "3.3",
      "phase": 3,
      "title": "Qwen",
      "path": "03-lab-architectures/04-qwen",
      "desc": {
        "en": "The consensus stack, then Qwen4's linear + sparse divergence.",
        "zh": "共识技术栈，以及 Qwen4 的线性 + 稀疏分化。"
      }
    },
    {
      "id": "3.4",
      "phase": 3,
      "title": "NVIDIA",
      "path": "03-lab-architectures/03-nvidia",
      "desc": {
        "en": "Nemotron-4 synthetic data, Nemotron-H hybrid, Llama-Nemotron.",
        "zh": "Nemotron-4 合成数据、Nemotron-H 混合、Llama-Nemotron。"
      }
    },
    {
      "id": "3.5",
      "phase": 3,
      "title": "MiniMax",
      "path": "03-lab-architectures/05-minimax",
      "desc": {
        "en": "Lightning Attention → MSA → MSA2 + MFlashKV.",
        "zh": "闪电注意力 → MSA → MSA2 + MFlashKV。"
      }
    },
    {
      "id": "3.6",
      "phase": 3,
      "title": "GLM",
      "path": "03-lab-architectures/06-glm",
      "desc": {
        "en": "Blank filling → CLM, hybrid reasoning, GLM-5's DSA + async RL.",
        "zh": "填空 → CLM、混合推理、GLM-5 的 DSA + 异步 RL。"
      }
    },
    {
      "id": "3.7",
      "phase": 3,
      "title": "Moonshot / Kimi",
      "path": "03-lab-architectures/07-moonshot",
      "desc": {
        "en": "K1.5 → K2 → KDA → K2.5 → K3 → K3.1 Pro.",
        "zh": "K1.5 → K2 → KDA → K2.5 → K3 → K3.1 Pro。"
      }
    },
    {
      "id": "4.1",
      "phase": 4,
      "title": "Scaling Laws",
      "path": "04-training-and-alignment/01-scaling-laws",
      "desc": {
        "en": "Kaplan → Chinchilla → the overtraining turn.",
        "zh": "Kaplan → Chinchilla → 过训练转向。"
      }
    },
    {
      "id": "4.2",
      "phase": 4,
      "title": "Pretraining",
      "path": "04-training-and-alignment/02-pretraining",
      "desc": {
        "en": "Tokenization, data mixing, curricula.",
        "zh": "分词、数据混合、课程。"
      }
    },
    {
      "id": "4.3",
      "phase": 4,
      "title": "Alignment",
      "path": "04-training-and-alignment/03-alignment",
      "desc": {
        "en": "RLHF, Constitutional AI, DPO, RLAIF.",
        "zh": "RLHF、Constitutional AI、DPO、RLAIF。"
      }
    },
    {
      "id": "4.4",
      "phase": 4,
      "title": "Reasoning",
      "path": "04-training-and-alignment/04-reasoning",
      "desc": {
        "en": "Chain-of-thought, self-consistency, R1-style RL.",
        "zh": "思维链、自一致性、R1 式 RL。"
      }
    },
    {
      "id": "5.1",
      "phase": 5,
      "title": "vLLM / PagedAttention",
      "path": "05-inference-and-serving/01-vllm-pagedattention",
      "desc": {
        "en": "OS-paging for the KV cache; near-zero fragmentation.",
        "zh": "KV 缓存的操作系统式分页；近零碎片。"
      }
    },
    {
      "id": "5.2",
      "phase": 5,
      "title": "SGLang / RadixAttention",
      "path": "05-inference-and-serving/02-sglang-radixattention",
      "desc": {
        "en": "Shared-prefix KV reuse via a radix tree.",
        "zh": "通过基数树复用共享前缀 KV。"
      }
    },
    {
      "id": "5.3",
      "phase": 5,
      "title": "Scheduling & Chunked Prefill",
      "path": "05-inference-and-serving/03-scheduling-chunked-prefill",
      "desc": {
        "en": "Piggyback decodes on compute-saturated prefill batches.",
        "zh": "让解码搭上计算饱和的预填充批次。"
      }
    },
    {
      "id": "5.4",
      "phase": 5,
      "title": "Speculative Decoding",
      "path": "05-inference-and-serving/04-speculative-decoding",
      "desc": {
        "en": "Draft k tokens, verify in one pass; Medusa, EAGLE, DSpark.",
        "zh": "草拟 k 个 token，一次前向验证；Medusa、EAGLE、DSpark。"
      }
    },
    {
      "id": "5.5",
      "phase": 5,
      "title": "Attention Kernels",
      "path": "05-inference-and-serving/05-attention-kernels",
      "desc": {
        "en": "FlashInfer and the kernel-level serving stack.",
        "zh": "FlashInfer 与内核级服务栈。"
      }
    }
  ],
  "innovations": [
    {
      "id": "attention",
      "term": "Scaled dot-product attention",
      "aliases": [
        "scaled dot-product attention",
        "self-attention",
        "multi-head attention"
      ],
      "type": "component",
      "category": "attention",
      "lab": "google",
      "model": "Transformer",
      "year": 2017,
      "module": "01-foundations/01-attention-is-all-you-need",
      "source": "arxiv-abstract",
      "oneLine": {
        "en": "The original Transformer's softmax(QKᵀ/√d)V attention, run in parallel across heads.",
        "zh": "原始 Transformer 的 softmax(QKᵀ/√d)V 注意力，并行运行于多个头。"
      },
      "why": {
        "en": "Replaced recurrence with content-based token mixing and made sequence models massively parallel.",
        "zh": "用基于内容的 token 混合取代循环，使序列模型可大规模并行。"
      },
      "detail": {
        "en": "Each head learns its own Q/K/V projection; heads are concatenated and projected back. This is the substrate every later attention variant modifies.",
        "zh": "每个头学习自己的 Q/K/V 投影；各头拼接后再投影。后续所有注意力变体都修改这一基底。"
      },
      "related": [
        "transformer",
        "gqa",
        "flashattn",
        "rope"
      ],
      "how": {
        "en": [
          "Project each token to Q, K and V; score every query against keys with QK^T/sqrt(d), softmax, then weight V.",
          "Multiple heads learn different projections; outputs are concatenated and projected back. Causal masking makes it autoregressive."
        ],
        "zh": []
      },
      "tradeoffs": {
        "en": [
          "Quadratic O(T^2 d) compute and T x T score memory.",
          "Exact softmax is powerful but expensive at long context."
        ],
        "zh": []
      }
    },
    {
      "id": "transformer",
      "term": "Transformer block",
      "aliases": [
        "Transformer block",
        "residual stream",
        "pre-LN"
      ],
      "type": "component",
      "category": "architecture",
      "lab": "google",
      "model": "Transformer",
      "year": 2017,
      "module": "01-foundations/02-transformer-anatomy",
      "source": "arxiv-abstract",
      "oneLine": {
        "en": "Attention + FFN sublayers around a residual stream, repeated with normalization.",
        "zh": "注意力 + FFN 子层围绕残差流堆叠，并配以归一化。"
      },
      "why": {
        "en": "The reusable shape of every decoder-only LLM: residual stream, pre-LN, KV cache.",
        "zh": "每个仅解码器 LLM 的可复用形态：残差流、pre-LN、KV 缓存。"
      },
      "detail": {
        "en": "Modern blocks normalize before each sublayer and keep a clean residual path; the KV cache is the decode-time state of attention.",
        "zh": "现代模块在每个子层前归一化并保持干净的残差路径；KV 缓存是注意力在解码时的状态。"
      },
      "related": [
        "attention",
        "rmsnorm",
        "swiglu"
      ],
      "how": {
        "en": [
          "A residual stream carries information through repeated attention and FFN sublayers.",
          "Pre-LN keeps the residual path clean; decode caches K/V so each new token attends to the past without recomputation."
        ],
        "zh": []
      },
      "tradeoffs": {
        "en": [
          "The residual stream is a single bottleneck across depth.",
          "KV cache grows with context length and dominates decode memory."
        ],
        "zh": []
      }
    },
    {
      "id": "bert-mlm",
      "term": "BERT / masked LM",
      "aliases": [
        "BERT",
        "masked language modeling",
        "MLM"
      ],
      "type": "component",
      "category": "pretraining",
      "lab": "google",
      "model": "BERT",
      "year": 2018,
      "module": "01-foundations/03-bert",
      "source": "arxiv-abstract",
      "oneLine": {
        "en": "Bidirectional encoder trained to predict masked tokens.",
        "zh": "双向编码器，训练目标是预测被掩码的 token。"
      },
      "why": {
        "en": "Established pretrain-then-finetune, but lost the LLM race to decoder-only CLM.",
        "zh": "确立了预训练–微调范式，但在 LLM 竞赛中输给仅解码器 CLM。"
      },
      "detail": {
        "en": "MLM sees both directions but cannot generate autoregressively; it survives today in embedding models such as NV-Embed.",
        "zh": "MLM 能看双向但不能自回归生成；它今天仍存在于 NV-Embed 等嵌入模型中。"
      },
      "related": [
        "gpt-clm",
        "attention"
      ],
      "how": {
        "en": [
          "Mask a fraction of input tokens and train a bidirectional encoder to predict them from both sides.",
          "The pretrained encoder is then fine-tuned on downstream classification/extraction tasks."
        ],
        "zh": []
      },
      "tradeoffs": {
        "en": [
          "MLM cannot generate text autoregressively.",
          "The fixed masking rate is a design choice, not a universal optimum."
        ],
        "zh": []
      }
    },
    {
      "id": "gpt-clm",
      "term": "Decoder-only CLM",
      "aliases": [
        "decoder-only",
        "causal language modeling",
        "next-token prediction",
        "CLM"
      ],
      "type": "component",
      "category": "pretraining",
      "lab": "openai",
      "model": "GPT",
      "year": 2018,
      "module": "01-foundations/04-gpt-family",
      "source": "arxiv-abstract",
      "oneLine": {
        "en": "Predict the next token with a causal decoder; scale it and in-context learning emerges.",
        "zh": "用因果解码器预测下一 token；规模化后上下文学习涌现。"
      },
      "why": {
        "en": "The objective and shape every flagship LLM now uses.",
        "zh": "如今每个旗舰 LLM 使用的目标与形态。"
      },
      "detail": {
        "en": "GPT-1/2/3 showed that next-token prediction on enough data yields a general-purpose few-shot learner.",
        "zh": "GPT-1/2/3 表明，在足够数据上做下一 token 预测可得到通用少样本学习器。"
      },
      "related": [
        "transformer",
        "cot",
        "chinchilla"
      ],
      "how": {
        "en": [
          "Predict the next token with a causal decoder; the loss is next-token cross-entropy.",
          "Scale data and parameters; in-context learning emerges without task-specific fine-tuning."
        ],
        "zh": []
      },
      "tradeoffs": {
        "en": [
          "Unidirectional attention cannot revise earlier tokens.",
          "Pretraining compute is large; inference cost scales with context."
        ],
        "zh": []
      }
    },
    {
      "id": "t5-span",
      "term": "T5 / span corruption",
      "aliases": [
        "T5",
        "span corruption",
        "text-to-text"
      ],
      "type": "component",
      "category": "pretraining",
      "lab": "google",
      "model": "T5",
      "year": 2019,
      "module": "01-foundations/05-t5",
      "source": "arxiv-abstract",
      "oneLine": {
        "en": "Cast every task as text-to-text and pretrain by corrupting spans.",
        "zh": "把所有任务统一为文本到文本，并通过破坏 span 预训练。"
      },
      "why": {
        "en": "The clean encoder-decoder alternative and a precursor to unified task interfaces.",
        "zh": "干净的编码器–解码器替代方案，也是统一任务接口的先驱。"
      },
      "detail": {
        "en": "T5's span-corruption objective and text-to-text framing influenced later instruction and multitask formats.",
        "zh": "T5 的 span corruption 目标与文本到文本框架影响了后来的指令与多任务格式。"
      },
      "related": [
        "bert-mlm",
        "attention"
      ],
      "how": {
        "en": [
          "Corrupt contiguous spans of text and train an encoder-decoder to reconstruct them.",
          "Cast every task as text-to-text, so the same interface handles translation, QA and classification."
        ],
        "zh": []
      },
      "tradeoffs": {
        "en": [
          "Encoder-decoder inference is heavier than decoder-only for chat.",
          "Span corruption is a pretraining proxy, not a task objective."
        ],
        "zh": []
      }
    },
    {
      "id": "rmsnorm",
      "term": "RMSNorm / Pre-LN",
      "aliases": [
        "RMSNorm",
        "Pre-LN",
        "pre-layer normalization",
        "LayerNorm"
      ],
      "type": "component",
      "category": "architecture",
      "lab": "google",
      "model": "LLM blocks",
      "year": 2019,
      "module": "02-architecture-innovations/02-normalization",
      "source": "arxiv-abstract",
      "oneLine": {
        "en": "Normalize before each sublayer and drop the mean subtraction in RMSNorm.",
        "zh": "在每个子层前归一化，并在 RMSNorm 中去掉均值减法。"
      },
      "why": {
        "en": "Keeps the residual path clean at depth and is cheaper than LayerNorm; universal in modern LLMs.",
        "zh": "在深层保持残差路径干净，且比 LayerNorm 更便宜；现代 LLM 的通用选择。"
      },
      "detail": {
        "en": "Pre-LN improves gradient flow for deep Transformers; RMSNorm keeps only the root-mean-square scale.",
        "zh": "Pre-LN 改善深层 Transformer 的梯度流；RMSNorm 只保留均方根缩放。"
      },
      "related": [
        "transformer",
        "swiglu"
      ],
      "how": {
        "en": [
          "Normalize each token before the sublayer; RMSNorm divides by the root-mean-square without subtracting the mean.",
          "Pre-LN keeps gradients stable in deep stacks and leaves the residual path unnormalized."
        ],
        "zh": []
      },
      "tradeoffs": {
        "en": [
          "Pre-LN and post-LN trade stability against representation strength.",
          "RMSNorm assumes scale, not centering, is the useful statistic."
        ],
        "zh": []
      }
    },
    {
      "id": "swiglu",
      "term": "SwiGLU",
      "aliases": [
        "SwiGLU",
        "gated linear unit",
        "GLU"
      ],
      "type": "component",
      "category": "architecture",
      "lab": "google",
      "model": "LLM FFNs",
      "year": 2020,
      "module": "02-architecture-innovations/04-activation-functions",
      "source": "arxiv-abstract",
      "oneLine": {
        "en": "A learned, data-dependent gate in the FFN: (xW₁ ⊙ silu(xW_gate))W_down.",
        "zh": "FFN 中学习得到的数据相关门控：(xW₁ ⊙ silu(xW_gate))W_down。"
      },
      "why": {
        "en": "Better quality per FLOP than ReLU/GELU FFNs; the default since PaLM.",
        "zh": "比 ReLU/GELU FFN 更高的每 FLOP 质量；自 PaLM 起成为默认。"
      },
      "detail": {
        "en": "The gate lets the model modulate the value path per token; d_ff is usually ~2.67·d to keep FLOPs comparable.",
        "zh": "门控让模型按 token 调制 value 路径；d_ff 通常取 ~2.67·d 以保持 FLOPs 可比。"
      },
      "related": [
        "transformer",
        "rmsnorm"
      ],
      "how": {
        "en": [
          "Compute a Swish gate and a linear up-projection, multiply them, then project down.",
          "Use d_ff about 2.67x d_model to keep FLOPs comparable to a ReLU FFN."
        ],
        "zh": []
      },
      "tradeoffs": {
        "en": [
          "The extra projection adds parameters.",
          "Gated activations can produce outliers in low precision."
        ],
        "zh": []
      }
    },
    {
      "id": "rope",
      "term": "RoPE",
      "aliases": [
        "Rotary Position Embedding",
        "RoPE",
        "rotary position"
      ],
      "type": "component",
      "category": "position",
      "lab": "zhui",
      "model": "RoFormer",
      "year": 2021,
      "module": "02-architecture-innovations/01-positional-encoding",
      "source": "arxiv-abstract",
      "oneLine": {
        "en": "Rotate Q and K by position so relative position emerges from their inner product.",
        "zh": "按位置旋转 Q 与 K，使相对位置由内积自然涌现。"
      },
      "why": {
        "en": "The universal positional encoding for modern LLMs, and the base for long-context extensions.",
        "zh": "现代 LLM 的通用位置编码，也是长上下文扩展的基础。"
      },
      "detail": {
        "en": "Because rotation is applied per frequency pair, the dot product depends on relative offset; YaRN and RoPE-base changes extend it to longer contexts.",
        "zh": "由于旋转按频率对施加，点积依赖相对偏移；YaRN 与 RoPE base 调整把它扩展到更长上下文。"
      },
      "related": [
        "attention",
        "yarn",
        "mla"
      ],
      "how": {
        "en": [
          "Rotate Q and K by position-dependent angles in frequency pairs.",
          "The dot product depends on relative offset, so position emerges without learned absolute embeddings."
        ],
        "zh": []
      },
      "tradeoffs": {
        "en": [
          "Long-context extension needs RoPE-base or frequency tuning.",
          "Rotation assumes a frequency schedule that may not fit every modality."
        ],
        "zh": []
      }
    },
    {
      "id": "yarn",
      "term": "YaRN",
      "aliases": [
        "YaRN",
        "RoPE scaling",
        "long-context extension"
      ],
      "type": "component",
      "category": "position",
      "lab": "community",
      "model": "Long-context LLMs",
      "year": 2023,
      "module": "02-architecture-innovations/01-positional-encoding",
      "source": "arxiv-abstract",
      "oneLine": {
        "en": "Interpolate RoPE frequencies and fine-tune briefly to extend context length.",
        "zh": "插值 RoPE 频率并短暂微调，以扩展上下文长度。"
      },
      "why": {
        "en": "The standard cheap path from 32K to 128K–1M context without retraining from scratch.",
        "zh": "从 32K 扩展到 128K–1M 上下文的标准低成本路径，无需从头训练。"
      },
      "detail": {
        "en": "YaRN rescales rotary frequencies and adds a small long-context adaptation phase; it is used by Qwen, DeepSeek and MiniMax among others.",
        "zh": "YaRN 重新缩放旋转频率并加入少量长上下文适配；Qwen、DeepSeek、MiniMax 等均使用。"
      },
      "related": [
        "rope",
        "qwen3",
        "deepseek-v4"
      ],
      "how": {
        "en": [
          "Rescale RoPE frequencies for longer contexts and apply a small long-context fine-tune.",
          "Optionally adjust attention temperature to stabilize extended positions."
        ],
        "zh": []
      },
      "tradeoffs": {
        "en": [
          "Extrapolation quality degrades far beyond the tuned range.",
          "The scale factor and fine-tune budget need tuning."
        ],
        "zh": []
      }
    },
    {
      "id": "gqa",
      "term": "GQA / MQA",
      "aliases": [
        "Grouped-Query Attention",
        "GQA",
        "Multi-Query Attention",
        "MQA"
      ],
      "type": "component",
      "category": "attention",
      "lab": "google",
      "model": "PaLM / Llama",
      "year": 2019,
      "module": "02-architecture-innovations/03-attention-efficiency",
      "source": "arxiv-abstract",
      "oneLine": {
        "en": "Share one or a few K/V heads across many query heads to shrink the KV cache.",
        "zh": "让多个查询头共享一个或少数 K/V 头，以缩小 KV 缓存。"
      },
      "why": {
        "en": "A near-free memory win; GQA became the 2023+ default, and MQA is the extreme case.",
        "zh": "近乎免费的内存收益；GQA 成为 2023 年后的默认，MQA 是极端情形。"
      },
      "detail": {
        "en": "MQA has one K/V head; GQA interpolates between MHA and MQA by grouping query heads. MiniMax-M4's MSA2 pushes this to 128 Q heads per KV head.",
        "zh": "MQA 只有一个 K/V 头；GQA 通过对查询头分组在 MHA 与 MQA 间插值。MiniMax-M4 的 MSA2 把它推到每 KV 头 128 个 Q 头。"
      },
      "related": [
        "attention",
        "flashattn",
        "mla",
        "msa2"
      ],
      "how": {
        "en": [
          "Group query heads so several share one K/V head; MQA is the extreme case with one KV head.",
          "This shrinks the KV cache and decode memory traffic at a small quality cost."
        ],
        "zh": []
      },
      "tradeoffs": {
        "en": [
          "Fewer KV heads can reduce retrieval quality.",
          "The group count is a memory/quality trade-off."
        ],
        "zh": []
      }
    },
    {
      "id": "flashattn",
      "term": "FlashAttention",
      "aliases": [
        "FlashAttention",
        "FlashAttention-2",
        "IO-aware attention"
      ],
      "type": "component",
      "category": "attention",
      "lab": "stanford",
      "model": "Kernel",
      "year": 2022,
      "module": "02-architecture-innovations/03-attention-efficiency",
      "source": "arxiv-abstract",
      "oneLine": {
        "en": "Fuse attention into an IO-aware kernel that never materializes the full T×T matrix in HBM.",
        "zh": "把注意力融合成 IO 感知内核，从不在 HBM 中物化完整 T×T 矩阵。"
      },
      "why": {
        "en": "Makes long-context attention practical by removing the memory-bandwidth wall.",
        "zh": "通过移除内存带宽墙，让长上下文注意力变得实用。"
      },
      "detail": {
        "en": "Tiling plus online softmax keeps attention tiles in SRAM; FlashAttention-2 improves parallelism and work partitioning.",
        "zh": "分块与在线 softmax 把注意力 tile 留在 SRAM；FlashAttention-2 改进并行度与工作划分。"
      },
      "related": [
        "attention",
        "gqa",
        "flashinfer"
      ],
      "how": {
        "en": [
          "Tile Q/K/V into SRAM-sized blocks and compute softmax online, never materializing the full T x T matrix in HBM.",
          "Recompute attention in the backward pass instead of storing the matrix."
        ],
        "zh": []
      },
      "tradeoffs": {
        "en": [
          "Kernel is hardware-specific and complex.",
          "It is exact attention; it does not remove O(T^2) FLOPs."
        ],
        "zh": []
      }
    },
    {
      "id": "moe",
      "term": "Sparse MoE",
      "aliases": [
        "Mixture of Experts",
        "MoE",
        "sparse MoE"
      ],
      "type": "component",
      "category": "moe",
      "lab": "google",
      "model": "Switch / GShard",
      "year": 2017,
      "module": "02-architecture-innovations/05-mixture-of-experts",
      "source": "arxiv-abstract",
      "oneLine": {
        "en": "Route each token to a small subset of FFN experts, scaling parameters without scaling per-token FLOPs.",
        "zh": "把每个 token 路由到少数 FFN 专家，扩展参数而不扩展每 token FLOPs。"
      },
      "why": {
        "en": "The defining architecture choice of 2024–2026 flagships: more capacity at fixed inference compute.",
        "zh": "2024–2026 旗舰模型的标志性架构选择：固定推理计算下获得更大容量。"
      },
      "detail": {
        "en": "Switch uses top-1 routing; GShard top-2; DeepSeekMoE adds shared experts and fine-grained routed experts.",
        "zh": "Switch 使用 top-1 路由；GShard 用 top-2；DeepSeekMoE 增加共享专家与细粒度路由专家。"
      },
      "related": [
        "shared-experts",
        "aux-free-moe",
        "stable-latentmoe"
      ],
      "how": {
        "en": [
          "A router sends each token to a top-k subset of FFN experts.",
          "Only the selected experts run, so total parameters grow without proportional per-token FLOPs."
        ],
        "zh": []
      },
      "tradeoffs": {
        "en": [
          "Routing can collapse or overload experts.",
          "Expert parallelism adds communication cost."
        ],
        "zh": []
      }
    },
    {
      "id": "shared-experts",
      "term": "Shared + fine-grained experts",
      "aliases": [
        "shared expert",
        "fine-grained experts",
        "DeepSeekMoE"
      ],
      "type": "component",
      "category": "moe",
      "lab": "deepseek",
      "model": "DeepSeekMoE",
      "year": 2024,
      "module": "02-architecture-innovations/05-mixture-of-experts",
      "source": "arxiv-abstract",
      "oneLine": {
        "en": "Keep always-on shared experts for common knowledge and many small routed experts for specialization.",
        "zh": "保留始终激活的共享专家承载通用知识，并用许多小型路由专家做专门化。"
      },
      "why": {
        "en": "Improves expert specialization and knowledge sharing at the same active budget.",
        "zh": "在相同激活预算下改善专家专门化与知识共享。"
      },
      "detail": {
        "en": "DeepSeek-V2/V3 popularized the pattern; Qwen4 uses 8 routed + 1 shared, Kimi K3 uses 16 routed + 2 shared.",
        "zh": "DeepSeek-V2/V3 推广了该模式；Qwen4 使用 8 路由 + 1 共享，Kimi K3 使用 16 路由 + 2 共享。"
      },
      "related": [
        "moe",
        "aux-free-moe",
        "deepseek-v3"
      ],
      "how": {
        "en": [
          "Keep always-on shared experts for common transformations.",
          "Add many small routed experts for specialization, with top-k routing."
        ],
        "zh": []
      },
      "tradeoffs": {
        "en": [
          "Shared capacity can dominate if routed experts are too small.",
          "Load balancing becomes harder as expert count grows."
        ],
        "zh": []
      }
    },
    {
      "id": "mamba",
      "term": "Mamba / SSM",
      "aliases": [
        "Mamba",
        "state-space model",
        "SSM",
        "selective SSM"
      ],
      "type": "component",
      "category": "efficiency",
      "lab": "cmu",
      "model": "Mamba",
      "year": 2023,
      "module": "02-architecture-innovations/06-alternative-architectures",
      "source": "arxiv-abstract",
      "oneLine": {
        "en": "A selective state-space recurrence with O(T) compute and fixed decode memory.",
        "zh": "选择性状态空间递推，O(T) 计算与固定解码内存。"
      },
      "why": {
        "en": "The main non-attention sequence mixer; its weakness on exact recall motivates hybrids.",
        "zh": "主要的非注意力序列混合器；其精确召回弱点催生了混合架构。"
      },
      "detail": {
        "en": "Input-dependent state transitions let Mamba filter information over time; hybrid stacks interleave it with attention.",
        "zh": "输入相关的状态转移让 Mamba 随时间过滤信息；混合栈把它与注意力交错。"
      },
      "related": [
        "linear-attn",
        "nemotron-h",
        "kimi-linear"
      ],
      "how": {
        "en": [
          "A selective state-space recurrence makes A, B, C input-dependent.",
          "A parallel scan computes the recurrence in O(T) work with fixed decode state."
        ],
        "zh": []
      },
      "tradeoffs": {
        "en": [
          "Exact recall is weaker than attention.",
          "Kernel and state-size choices matter in practice."
        ],
        "zh": []
      }
    },
    {
      "id": "linear-attn",
      "term": "Linear attention",
      "aliases": [
        "linear attention",
        "Lightning Attention",
        "KDA",
        "Gated DeltaNet"
      ],
      "type": "component",
      "category": "efficiency",
      "lab": "community",
      "model": "Linear-attention family",
      "year": 2020,
      "module": "02-architecture-innovations/06-alternative-architectures",
      "source": "arxiv-abstract",
      "oneLine": {
        "en": "Replace softmax with a kernel feature map and maintain a fixed-size recurrent state.",
        "zh": "用核特征映射替换 softmax，并维护固定大小的循环状态。"
      },
      "why": {
        "en": "O(T) compute and no growing KV cache; the basis of MiniMax-01, Kimi Linear and Qwen4's linear layers.",
        "zh": "O(T) 计算且无增长 KV 缓存；MiniMax-01、Kimi Linear、Qwen4 线性层的基础。"
      },
      "detail": {
        "en": "The associativity trick computes φ(K)ᵀV as a d×d state; the quality gap on exact retrieval is why labs hybridize it with attention.",
        "zh": "结合律技巧把 φ(K)ᵀV 计算为 d×d 状态；精确检索上的质量差距正是实验室将其与注意力混合的原因。"
      },
      "related": [
        "mamba",
        "minimax-01",
        "kimi-linear",
        "gated-deltanet"
      ],
      "how": {
        "en": [
          "Replace softmax with a kernel feature map phi and use associativity to maintain a d x d state.",
          "Chunked/prefix-scan forms parallelize training while decode stays recurrent."
        ],
        "zh": []
      },
      "tradeoffs": {
        "en": [
          "The phi kernel loses softmax's sharp retrieval.",
          "State size and numerical stability are practical limits."
        ],
        "zh": []
      }
    },
    {
      "id": "palm",
      "term": "PaLM",
      "aliases": [
        "PaLM",
        "Pathways"
      ],
      "type": "model",
      "category": "scale",
      "lab": "google",
      "model": "PaLM",
      "year": 2022,
      "module": "03-lab-architectures/01-google",
      "source": "arxiv-abstract",
      "oneLine": {
        "en": "540B dense Transformer trained across Pathways; strong few-shot and reasoning results.",
        "zh": "在 Pathways 上训练的 540B 稠密 Transformer；强少样本与推理结果。"
      },
      "why": {
        "en": "Showed dense scale plus clean systems could reach frontier quality and popularized SwiGLU.",
        "zh": "表明稠密规模加干净系统可达前沿质量，并推广了 SwiGLU。"
      },
      "detail": {
        "en": "PaLM's parallel FFN and SwiGLU choices became standard; it is the scale-era predecessor to Gemini.",
        "zh": "PaLM 的并行 FFN 与 SwiGLU 选择成为标准；它是 Gemini 之前的规模时代前身。"
      },
      "related": [
        "swiglu",
        "chinchilla",
        "gemini"
      ],
      "how": {
        "en": [
          "A 540B dense decoder-only Transformer trained across Pathways.",
          "Parallel FFN and SwiGLU improve hardware utilization and quality."
        ],
        "zh": []
      },
      "tradeoffs": {
        "en": [
          "Dense inference is expensive at 540B.",
          "Closed training details limit reproduction."
        ],
        "zh": []
      }
    },
    {
      "id": "chinchilla",
      "term": "Chinchilla scaling law",
      "aliases": [
        "Chinchilla",
        "compute-optimal",
        "20 tokens per parameter"
      ],
      "type": "training",
      "category": "scaling",
      "lab": "google",
      "model": "Chinchilla",
      "year": 2022,
      "module": "04-training-and-alignment/01-scaling-laws",
      "source": "arxiv-abstract",
      "oneLine": {
        "en": "For a fixed compute budget, scale parameters and tokens roughly equally (~20 tokens/param).",
        "zh": "固定计算预算下，参数与 token 应大致等比例扩展（约 20 token/参数）。"
      },
      "why": {
        "en": "GPT-3 was undertrained; the law triggered the 2024+ overtraining turn for cheaper inference.",
        "zh": "GPT-3 训练不足；该定律触发了 2024 年后为更廉价推理而过度训练的转向。"
      },
      "detail": {
        "en": "Chinchilla showed smaller models trained on more tokens can beat larger undertrained ones; modern small models go far beyond 20 tok/param.",
        "zh": "Chinchilla 表明更小模型用更多 token 训练可胜过更大但训练不足的模型；现代小模型远超 20 token/参数。"
      },
      "related": [
        "palm",
        "gpt-clm"
      ],
      "how": {
        "en": [
          "For fixed compute, scale parameters and training tokens roughly equally.",
          "The fitted law predicts ~20 tokens per parameter as compute-optimal."
        ],
        "zh": []
      },
      "tradeoffs": {
        "en": [
          "Inference-optimal training favors more tokens per parameter.",
          "The exact constants depend on the data and architecture."
        ],
        "zh": []
      },
      "graphNode": "chinchilla"
    },
    {
      "id": "gemini",
      "term": "Gemini",
      "aliases": [
        "Gemini",
        "native multimodality"
      ],
      "type": "model",
      "category": "multimodal",
      "lab": "google",
      "model": "Gemini",
      "year": 2023,
      "module": "03-lab-architectures/01-google",
      "source": "arxiv-abstract",
      "oneLine": {
        "en": "A family trained natively multimodal from the start, with long-context variants.",
        "zh": "从一开始就原生多模态训练，并提供长上下文变体。"
      },
      "why": {
        "en": "Established native multimodality and very long context as first-class frontier features.",
        "zh": "把原生多模态与超长上下文确立为一等前沿特性。"
      },
      "detail": {
        "en": "Gemini 1.5 pushed context to millions of tokens; later labs followed with native vision in pretraining.",
        "zh": "Gemini 1.5 把上下文推到数百万 token；后续实验室在预训练中加入原生视觉。"
      },
      "related": [
        "palm",
        "kimi-k25",
        "minimax-m4"
      ],
      "how": {
        "en": [
          "Train natively on interleaved text, images, audio and video from the start.",
          "Long-context variants extend the window to millions of tokens."
        ],
        "zh": []
      },
      "tradeoffs": {
        "en": [
          "Closed model; architecture details are limited.",
          "Native multimodality increases data and compute complexity."
        ],
        "zh": []
      }
    },
    {
      "id": "deepseek-v2",
      "term": "DeepSeek-V2",
      "aliases": [
        "DeepSeek-V2",
        "DeepSeek V2"
      ],
      "type": "model",
      "category": "moe",
      "lab": "deepseek",
      "model": "DeepSeek-V2",
      "year": 2024,
      "module": "03-lab-architectures/02-deepseek",
      "source": "arxiv-abstract",
      "oneLine": {
        "en": "Introduced MLA and a fine-grained shared-expert MoE: 236B total / 21B active.",
        "zh": "引入 MLA 与细粒度共享专家 MoE：236B 总参 / 21B 激活。"
      },
      "why": {
        "en": "Cut KV cache ~10–20× vs MHA at matched quality and became the DeepSeek template.",
        "zh": "在质量相当下把 KV 缓存削减约 10–20×，成为 DeepSeek 模板。"
      },
      "detail": {
        "en": "MLA caches a low-rank latent and reconstructs K/V on the fly; a decoupled RoPE key path carries position.",
        "zh": "MLA 缓存低秩潜变量并在计算时重建 K/V；解耦的 RoPE key 路径承载位置。"
      },
      "related": [
        "mla",
        "moe",
        "deepseek-v3"
      ],
      "how": {
        "en": [
          "Compress K/V into a low-rank latent with MLA and reconstruct per-head K/V on the fly.",
          "Pair it with a fine-grained shared-expert MoE: 236B total / 21B active."
        ],
        "zh": []
      },
      "tradeoffs": {
        "en": [
          "MLA adds projection and RoPE-decoupling complexity.",
          "MoE routing and balancing add systems overhead."
        ],
        "zh": []
      },
      "graphNode": "deepseek-v2"
    },
    {
      "id": "deepseek-v3",
      "term": "DeepSeek-V3",
      "aliases": [
        "DeepSeek-V3",
        "DeepSeek V3"
      ],
      "type": "model",
      "category": "moe",
      "lab": "deepseek",
      "model": "DeepSeek-V3",
      "year": 2024,
      "module": "03-lab-architectures/02-deepseek",
      "source": "arxiv-abstract",
      "oneLine": {
        "en": "671B total / 37B active, trained on 14.8T tokens for ~2.8M H800-hours.",
        "zh": "671B 总参 / 37B 激活，14.8T token 训练，约 2.8M H800 小时。"
      },
      "why": {
        "en": "Made frontier-class MoE training unexpectedly cheap and established the open-flagship recipe.",
        "zh": "让前沿级 MoE 训练意外便宜，并确立了开源旗舰配方。"
      },
      "detail": {
        "en": "V3 combines MLA, aux-loss-free load balancing, fine-grained shared experts and MTP.",
        "zh": "V3 结合 MLA、无辅助损失负载均衡、细粒度共享专家与 MTP。"
      },
      "related": [
        "mla",
        "aux-free-moe",
        "mtp",
        "deepseek-r1"
      ],
      "how": {
        "en": [
          "671B total / 37B active MoE with MLA, aux-loss-free balancing and MTP.",
          "Train on 14.8T tokens for about 2.788M H800-hours."
        ],
        "zh": []
      },
      "tradeoffs": {
        "en": [
          "Active parameters are still large for local serving.",
          "The training-cost figure is self-reported."
        ],
        "zh": []
      },
      "graphNode": "deepseek-v3"
    },
    {
      "id": "deepseek-r1",
      "term": "DeepSeek-R1",
      "aliases": [
        "DeepSeek-R1",
        "R1",
        "R1-Zero"
      ],
      "type": "model",
      "category": "reasoning",
      "lab": "deepseek",
      "model": "DeepSeek-R1",
      "year": 2025,
      "module": "04-training-and-alignment/04-reasoning",
      "source": "arxiv-abstract",
      "oneLine": {
        "en": "Pure GRPO RL on the V3 base produced emergent long reasoning without human CoT SFT.",
        "zh": "在 V3 基座上做纯 GRPO RL，无需人工 CoT SFT 即涌现长推理。"
      },
      "why": {
        "en": "Reset the reasoning field: RL, not imitation, can elicit reasoning; then distill it into small models.",
        "zh": "重置了推理领域：是 RL 而非模仿激发了推理；随后可蒸馏进小模型。"
      },
      "detail": {
        "en": "R1-Zero showed emergent self-verification; R1 adds a small cold-start SFT to improve readability.",
        "zh": "R1-Zero 展示了涌现的自验证；R1 加入少量冷启动 SFT 以改善可读性。"
      },
      "related": [
        "grpo",
        "cot",
        "kimi-k15"
      ],
      "how": {
        "en": [
          "Apply GRPO RL directly to the V3 base with accuracy/format rewards.",
          "R1-Zero shows emergent long reasoning; R1 adds a small cold-start SFT, then distills into small models."
        ],
        "zh": []
      },
      "tradeoffs": {
        "en": [
          "Reward design strongly shapes behavior.",
          "Long reasoning traces increase inference cost."
        ],
        "zh": []
      },
      "graphNode": "deepseek-r1"
    },
    {
      "id": "deepseek-v32",
      "term": "DeepSeek-V3.2",
      "aliases": [
        "DeepSeek-V3.2",
        "V3.2",
        "DSA"
      ],
      "type": "model",
      "category": "attention",
      "lab": "deepseek",
      "model": "DeepSeek-V3.2",
      "year": 2025,
      "module": "03-lab-architectures/02-deepseek",
      "source": "arxiv-abstract",
      "oneLine": {
        "en": "Added DeepSeek Sparse Attention (DSA) and scaled RL to GPT-5-comparable reasoning.",
        "zh": "加入 DeepSeek 稀疏注意力（DSA），并把 RL 扩展到与 GPT-5 可比的推理。"
      },
      "why": {
        "en": "First DeepSeek attention redesign since MLA; DSA was later adopted by GLM-5 and Kimi K3.1 Pro.",
        "zh": "自 MLA 以来 DeepSeek 首次注意力重设计；DSA 后来被 GLM-5 与 Kimi K3.1 Pro 采纳。"
      },
      "detail": {
        "en": "V3.2 also introduced a large-scale agentic task-synthesis pipeline; V3.2-Speciale reached IMO/IOI gold.",
        "zh": "V3.2 还引入大规模智能体任务合成流水线；V3.2-Speciale 达到 IMO/IOI 金牌。"
      },
      "related": [
        "dsa",
        "grpo",
        "glm5"
      ],
      "how": {
        "en": [
          "Add DeepSeek Sparse Attention (DSA) to reduce long-context compute.",
          "Scale RL and add a large-scale agentic task-synthesis pipeline."
        ],
        "zh": []
      },
      "tradeoffs": {
        "en": [
          "The abstract does not define DSA's exact sparse pattern.",
          "RL and agentic gains are lab-reported."
        ],
        "zh": []
      },
      "graphNode": "deepseek-v32"
    },
    {
      "id": "deepseek-v4",
      "term": "DeepSeek-V4",
      "aliases": [
        "DeepSeek-V4",
        "V4-Pro",
        "V4-Flash"
      ],
      "type": "model",
      "category": "attention",
      "lab": "deepseek",
      "model": "DeepSeek-V4",
      "year": 2026,
      "module": "03-lab-architectures/02-deepseek",
      "source": "arxiv-abstract",
      "oneLine": {
        "en": "Hybrid CSA+HCA attention, mHC residuals and Muon; 1M context at 10% of V3.2 KV cache.",
        "zh": "混合 CSA+HCA 注意力、mHC 残差与 Muon；1M 上下文仅需 V3.2 的 10% KV 缓存。"
      },
      "why": {
        "en": "Showed hybrid sparse/compressed attention can make routine 1M-token serving feasible.",
        "zh": "表明混合稀疏/压缩注意力可使常规 1M token 服务可行。"
      },
      "detail": {
        "en": "V4-Pro is 1.6T/49B and V4-Flash 284B/13B; both use 27% of V3.2 single-token FLOPs at 1M.",
        "zh": "V4-Pro 为 1.6T/49B，V4-Flash 为 284B/13B；1M 下均使用 V3.2 单 token FLOPs 的 27%。"
      },
      "related": [
        "csa-hca",
        "muon",
        "deepseek-v41"
      ],
      "how": {
        "en": [
          "Two MoEs: V4-Pro (1.6T total / 49B active) and V4-Flash (284B / 13B), both with a 1M-token context.",
          "A hybrid attention stack combines Compressed Sparse Attention (CSA) and Heavily Compressed Attention (HCA) to attack long-context compute and KV memory.",
          "Manifold-Constrained Hyper-Connections (mHC) modify the residual stream; the Muon optimizer replaces AdamW for matrix parameters.",
          "At 1M tokens, V4-Pro uses 27% of V3.2's single-token FLOPs and 10% of its KV cache."
        ],
        "zh": [
          "两个 MoE：V4-Pro（1.6T 总参 / 49B 激活）与 V4-Flash（284B / 13B），均支持 1M token 上下文。",
          "混合注意力栈结合 Compressed Sparse Attention（CSA）与 Heavily Compressed Attention（HCA），同时攻击长上下文计算与 KV 内存。",
          "Manifold-Constrained Hyper-Connections（mHC）修改残差流；Muon 优化器取代 AdamW 处理矩阵参数。",
          "在 1M token 下，V4-Pro 使用 V3.2 单 token FLOPs 的 27% 与 KV 缓存的 10%。"
        ]
      },
      "tradeoffs": {
        "en": [
          "The abstract names CSA/HCA and mHC but does not define their exact mechanisms; the PDF is the source for details.",
          "The efficiency figures are lab-reported at 1M context, not independently reproduced."
        ],
        "zh": [
          "摘要命名了 CSA/HCA 与 mHC，但未定义其精确机制；细节以 PDF 为准。",
          "效率数字是 1M 上下文下的实验室自述，未经独立复现。"
        ]
      },
      "graphNode": "deepseek-v4"
    },
    {
      "id": "deepseek-v41",
      "term": "DeepSeek-V4.1-Flash",
      "aliases": [
        "DeepSeek-V4.1-Flash",
        "V4.1-Flash",
        "CED",
        "CSA2"
      ],
      "type": "model",
      "category": "efficiency",
      "lab": "deepseek",
      "model": "DeepSeek-V4.1-Flash",
      "year": 2026,
      "module": "03-lab-architectures/02-deepseek",
      "source": "arxiv-pdf",
      "oneLine": {
        "en": "CED (8B prefill / 16B decode) + CSA2 cross-layer reuse + FP4 KV + SWA Bounded Replay; 890 B/token.",
        "zh": "CED（预填充 8B / 解码 16B）+ CSA2 跨层复用 + FP4 KV + SWA Bounded Replay；890 B/token。"
      },
      "why": {
        "en": "Pushes KV-cache compression to ~1/4 global and ~1/8 persistent vs V4-Flash.",
        "zh": "把 KV 缓存压缩到 V4-Flash 的约 1/4 全局、1/8 持久。"
      },
      "detail": {
        "en": "The 552B backbone plus 196B Engram is pretrained on 45T multimodal tokens; only half the layers run during prefill.",
        "zh": "552B 主干加 196B Engram 在 45T 多模态 token 上预训练；预填充只跑一半层。"
      },
      "related": [
        "ced",
        "csa2",
        "swa-replay",
        "engram",
        "deepseek-v4"
      ],
      "how": {
        "en": [
          "CED splits the 40-layer backbone into a 20-layer causal encoder and a 20-layer decoder; decoder global KV is projected from the encoder's final hidden state.",
          "Prefill runs only the encoder half, activating 8B parameters instead of 16B during decode.",
          "CSA2 reuses main KV and indexer keys across layers; FP4 KV caching shrinks the global cache to 890 bytes/token.",
          "SWA Bounded Replay removes SWA KV from the persistent cache and replays only the last n_win tokens when needed."
        ],
        "zh": [
          "CED 把 40 层主干拆成 20 层因果编码器与 20 层解码器；解码器全局 KV 从编码器最终隐藏状态投影。",
          "预填充只跑编码器一半，激活 8B 参数而非解码时的 16B。",
          "CSA2 跨层复用主 KV 与索引器 key；FP4 KV 缓存把全局缓存压到 890 字节/token。",
          "SWA Bounded Replay 把 SWA KV 移出持久缓存，需要时只 replay 最后 n_win 个 token。"
        ]
      },
      "tradeoffs": {
        "en": [
          "SWA Bounded Replay is approximate; the paper reports negligible quality impact but flags untested boundary cases.",
          "CSA2 selection errors and the 1/4, 1/8 cache numbers are lab-reported."
        ],
        "zh": [
          "SWA Bounded Replay 是近似的；论文称质量影响可忽略，但标记了未测试的边界情形。",
          "CSA2 选择误差与 1/4、1/8 缓存数字均为实验室自述。"
        ]
      },
      "graphNode": "deepseek-v41"
    },
    {
      "id": "qwen3",
      "term": "Qwen3",
      "aliases": [
        "Qwen3",
        "Qwen 3"
      ],
      "type": "model",
      "category": "reasoning",
      "lab": "qwen",
      "model": "Qwen3",
      "year": 2025,
      "module": "03-lab-architectures/04-qwen",
      "source": "arxiv-abstract",
      "oneLine": {
        "en": "Unified thinking/non-thinking modes plus an explicit thinking budget; 0.6B–235B, 119 languages.",
        "zh": "统一思考/非思考模式与显式思考预算；0.6B–235B，119 种语言。"
      },
      "why": {
        "en": "One model serves both fast chat and deliberate reasoning; effort becomes a runtime control.",
        "zh": "一个模型同时服务快速聊天与深思推理；努力程度成为运行时控制。"
      },
      "detail": {
        "en": "Qwen3 eliminates the separate chat/reasoning model split and distills flagship knowledge into small models.",
        "zh": "Qwen3 消除了聊天/推理模型的分裂，并把旗舰知识蒸馏到小模型。"
      },
      "related": [
        "qwen4",
        "cot",
        "grpo"
      ],
      "how": {
        "en": [
          "One model exposes thinking and non-thinking modes via chat template/query.",
          "A thinking budget controls inference compute; flagship knowledge is distilled into small models."
        ],
        "zh": []
      },
      "tradeoffs": {
        "en": [
          "Mode switching depends on the serving stack.",
          "Budget control is not a guarantee of reasoning quality."
        ],
        "zh": []
      },
      "graphNode": "qwen3"
    },
    {
      "id": "qwen4",
      "term": "Qwen4",
      "aliases": [
        "Qwen4",
        "Qwen4-35B-A3B"
      ],
      "type": "model",
      "category": "attention",
      "lab": "qwen",
      "model": "Qwen4-35B-A3B",
      "year": 2026,
      "module": "03-lab-architectures/04-qwen",
      "source": "model-card",
      "oneLine": {
        "en": "Hybrid Gated DeltaNet + Qwen Sparse Attention, 256-expert MoE, n-gram embedding, native 1M.",
        "zh": "混合 Gated DeltaNet + Qwen Sparse Attention、256 专家 MoE、n-gram embedding、原生 1M。"
      },
      "why": {
        "en": "The consensus-stack lab diverges: 30 linear + 10 sparse layers at only 3B active.",
        "zh": "共识技术栈实验室分化：30 个线性层 + 10 个稀疏层，仅 3B 激活。"
      },
      "detail": {
        "en": "The LM is 35B with 3B active, plus 20B n-gram and 2B MTP parameters; the 20B lookup table adds capacity without dense FLOPs.",
        "zh": "LM 为 35B、激活 3B，另有 20B n-gram 与 2B MTP 参数；20B 查找表在不增加稠密 FLOPs 下增加容量。"
      },
      "related": [
        "gated-deltanet",
        "qwen-sparse",
        "ngram-embed",
        "qwen3"
      ],
      "how": {
        "en": [
          "30 Gated DeltaNet layers provide linear-time, fixed-state sequence mixing.",
          "10 Qwen Sparse Attention layers provide periodic exact attention over a 2,048-token/512-block budget.",
          "256 experts (8 routed + 1 shared) and a 20B n-gram lookup table add capacity at a 3B active budget."
        ],
        "zh": [
          "30 个 Gated DeltaNet 层提供线性时间、固定状态的序列混合。",
          "10 个 Qwen Sparse Attention 层在 2,048-token/512-block 预算上提供周期性精确注意力。",
          "256 专家（8 路由 + 1 共享）与 20B n-gram 查找表在 3B 激活预算下增加容量。"
        ]
      },
      "tradeoffs": {
        "en": [
          "Qwen4 is model-card sourced; the card does not define the sparse block size or the full Gated DeltaNet recurrence.",
          "The 20B n-gram table saves dense FLOPs but adds memory capacity."
        ],
        "zh": [
          "Qwen4 仅来自模型卡；模型卡未定义稀疏块大小或完整 Gated DeltaNet 递推。",
          "20B n-gram 表节省稠密 FLOPs，但增加内存容量。"
        ]
      },
      "graphNode": "qwen4"
    },
    {
      "id": "nemotron4",
      "term": "Nemotron-4 340B",
      "aliases": [
        "Nemotron-4",
        "Nemotron-4 340B"
      ],
      "type": "model",
      "category": "alignment",
      "lab": "nvidia",
      "model": "Nemotron-4 340B",
      "year": 2024,
      "module": "03-lab-architectures/03-nvidia",
      "source": "arxiv-abstract",
      "oneLine": {
        "en": "A 340B open model with a fully open synthetic-data alignment pipeline.",
        "zh": "340B 开源模型，配套完全开放的合成数据对齐流水线。"
      },
      "why": {
        "en": "Released the reward/SFT models too, making alignment data reproducible.",
        "zh": "同时发布奖励/SFT 模型，使对齐数据可复现。"
      },
      "detail": {
        "en": "The pipeline generates diverse synthetic preference and SFT data, reducing reliance on human annotation.",
        "zh": "该流水线生成多样合成偏好与 SFT 数据，减少对人工标注的依赖。"
      },
      "related": [
        "rlhf",
        "llama-nemotron"
      ],
      "how": {
        "en": [
          "Generate synthetic SFT and preference data with a trained generator.",
          "Release the reward/SFT models alongside the 340B model for reproducibility."
        ],
        "zh": []
      },
      "tradeoffs": {
        "en": [
          "Synthetic data can amplify generator biases.",
          "The alignment pipeline is compute-heavy."
        ],
        "zh": []
      }
    },
    {
      "id": "nemotron-h",
      "term": "Nemotron-H",
      "aliases": [
        "Nemotron-H",
        "Mamba hybrid"
      ],
      "type": "model",
      "category": "efficiency",
      "lab": "nvidia",
      "model": "Nemotron-H",
      "year": 2025,
      "module": "03-lab-architectures/03-nvidia",
      "source": "arxiv-abstract",
      "oneLine": {
        "en": "Mostly Mamba/SSM layers with periodic attention, plus depth-up-scaling.",
        "zh": "以 Mamba/SSM 层为主并周期性插入注意力，外加深度上扩展。"
      },
      "why": {
        "en": "NVIDIA's production bet on hybrid sequence mixing for cheaper long-context inference.",
        "zh": "NVIDIA 对混合序列混合的生产级押注，以降低长上下文推理成本。"
      },
      "detail": {
        "en": "The hybrid keeps exact attention where retrieval matters and uses SSM layers for the cheap bulk.",
        "zh": "混合架构在检索重要处保留精确注意力，用 SSM 层承担廉价主体。"
      },
      "related": [
        "mamba",
        "linear-attn",
        "minimax-01"
      ],
      "how": {
        "en": [
          "Interleave Mamba/SSM layers with periodic attention layers.",
          "Use depth-up-scaling to extend a pretrained model instead of training from scratch."
        ],
        "zh": []
      },
      "tradeoffs": {
        "en": [
          "Hybrid scheduling is complex.",
          "SSM layers trade exact recall for efficiency."
        ],
        "zh": []
      },
      "graphNode": "nemotron-h"
    },
    {
      "id": "llama-nemotron",
      "term": "Llama-Nemotron",
      "aliases": [
        "Llama-Nemotron",
        "reasoning toggle"
      ],
      "type": "model",
      "category": "reasoning",
      "lab": "nvidia",
      "model": "Llama-Nemotron",
      "year": 2025,
      "module": "03-lab-architectures/03-nvidia",
      "source": "arxiv-abstract",
      "oneLine": {
        "en": "Open reasoning models with a system-prompt reasoning toggle and efficient distillation.",
        "zh": "开源推理模型，带系统提示推理开关与高效蒸馏。"
      },
      "why": {
        "en": "Shows reasoning depth can be a serving-time switch rather than a separate model.",
        "zh": "表明推理深度可以是服务时开关，而非单独模型。"
      },
      "detail": {
        "en": "The family uses a reasoning on/off toggle and distills larger reasoning teachers into efficient models.",
        "zh": "该系列使用推理开/关切换，并把更大推理教师蒸馏进高效模型。"
      },
      "related": [
        "qwen3",
        "glm45",
        "deepseek-r1"
      ],
      "how": {
        "en": [
          "Expose a reasoning on/off toggle through the system prompt.",
          "Distill larger reasoning teachers into efficient open models."
        ],
        "zh": []
      },
      "tradeoffs": {
        "en": [
          "Toggle behavior depends on prompt adherence.",
          "Distillation caps the student at teacher quality."
        ],
        "zh": []
      }
    },
    {
      "id": "minimax-01",
      "term": "MiniMax-01",
      "aliases": [
        "MiniMax-01",
        "Lightning Attention"
      ],
      "type": "model",
      "category": "efficiency",
      "lab": "minimax",
      "model": "MiniMax-01",
      "year": 2025,
      "module": "03-lab-architectures/05-minimax",
      "source": "arxiv-abstract",
      "oneLine": {
        "en": "456B/45.9B MoE with 7 of 8 layers using Lightning linear attention, for 1M–4M context.",
        "zh": "456B/45.9B MoE，每 8 层中 7 层使用 Lightning 线性注意力，支持 1M–4M 上下文。"
      },
      "why": {
        "en": "First production-scale proof that linear attention can ship in a frontier-class model.",
        "zh": "首个生产级证明：线性注意力可落地于前沿级模型。"
      },
      "detail": {
        "en": "The periodic softmax layer supplies exact recall; the linear bulk gives O(T) compute and fixed decode memory.",
        "zh": "周期性 softmax 层提供精确召回；线性主体提供 O(T) 计算与固定解码内存。"
      },
      "related": [
        "linear-attn",
        "minimax-m3",
        "nemotron-h"
      ],
      "how": {
        "en": [
          "Use Lightning linear attention in 7 of every 8 layers, with one softmax layer for exact recall.",
          "A 456B/45.9B MoE keeps active compute manageable at 1M–4M context."
        ],
        "zh": []
      },
      "tradeoffs": {
        "en": [
          "Linear attention weakens exact retrieval.",
          "Kernel speed is hardware-specific."
        ],
        "zh": []
      },
      "graphNode": "minimax-01"
    },
    {
      "id": "minimax-m3",
      "term": "MiniMax-M3 / MSA",
      "aliases": [
        "MiniMax-M3",
        "MSA",
        "MiniMax Sparse Attention"
      ],
      "type": "model",
      "category": "attention",
      "lab": "minimax",
      "model": "MiniMax-M3",
      "year": 2026,
      "module": "03-lab-architectures/05-minimax",
      "source": "arxiv-abstract",
      "oneLine": {
        "en": "Pivots to blockwise sparse softmax: an Index Branch selects top-k KV blocks per GQA group.",
        "zh": "转向分块稀疏 softmax：索引分支为每个 GQA 组选择 top-k KV 块。"
      },
      "why": {
        "en": "28.4× attention compute reduction at 1M context while keeping exact attention inside selected blocks.",
        "zh": "1M 上下文下注意力计算降低 28.4×，同时在选中块内保持精确注意力。"
      },
      "detail": {
        "en": "MSA keeps softmax but makes it sparse; the within-lab pivot from linear (M-01) to sparse is the clearest 2026 signal.",
        "zh": "MSA 保留 softmax 但使其稀疏；从线性（M-01）到稀疏的同实验室转向是 2026 最清晰信号。"
      },
      "related": [
        "msa2",
        "dsa",
        "minimax-01"
      ],
      "how": {
        "en": [
          "MSA is blockwise sparse softmax attention built on GQA, not a linear-attention replacement.",
          "An Index Branch scores KV blocks and selects a top-k subset independently for each GQA group.",
          "A Main Branch runs exact softmax attention over the selected blocks, preserving exact retrieval inside them.",
          "The co-designed kernel reports 28.4x less per-token attention compute at 1M context, 14.2x prefill and 7.6x decode speedups on H800."
        ],
        "zh": [
          "MSA 是建立在 GQA 上的分块稀疏 softmax 注意力，而不是线性注意力替代。",
          "索引分支对 KV 块打分，并为每个 GQA 组独立选择 top-k 子集。",
          "主分支在选中块上运行精确 softmax 注意力，保留块内精确检索。",
          "协同设计内核报告 1M 上下文每 token 注意力计算减少 28.4x，H800 上预填充 14.2x、解码 7.6x 加速。"
        ]
      },
      "tradeoffs": {
        "en": [
          "Sparse block selection can miss relevant tokens; quality depends on the indexer.",
          "The 28.4x/14.2x/7.6x numbers are lab-reported and hardware-specific."
        ],
        "zh": [
          "稀疏块选择可能漏掉相关 token；质量依赖索引器。",
          "28.4x/14.2x/7.6x 数字为实验室自述且与硬件相关。"
        ]
      },
      "graphNode": "minimax-m3"
    },
    {
      "id": "minimax-m4",
      "term": "MiniMax-M4 / MSA2",
      "aliases": [
        "MiniMax-M4",
        "MSA2",
        "MFlashKV"
      ],
      "type": "model",
      "category": "attention",
      "lab": "minimax",
      "model": "MiniMax-M4",
      "year": 2026,
      "module": "03-lab-architectures/05-minimax",
      "source": "technical-report-pdf",
      "oneLine": {
        "en": "2.74T/66B MoE with MSA2, MFlashKV SSD offload, Muon, QAT, and 28 RL experts → MOPD.",
        "zh": "2.74T/66B MoE，配 MSA2、MFlashKV SSD 卸载、Muon、QAT，以及 28 个 RL 专家 → MOPD。"
      },
      "why": {
        "en": "Treats efficient attention as a memory-hierarchy problem: 4 KiB page-aligned blocks, index lookahead, SSD-backed KV.",
        "zh": "把高效注意力当作内存层次问题：4 KiB 页对齐块、索引前瞻、SSD 后端 KV。"
      },
      "detail": {
        "en": "MSA2 uses 128 Q heads per shared KV head, 16-token blocks, a compressed 16-head indexer, and 2-layer lookahead.",
        "zh": "MSA2 每共享 KV 头配 128 个 Q 头、16-token 块、16 头压缩索引器与 2 层前瞻。"
      },
      "related": [
        "msa2",
        "mflashkv",
        "gqa",
        "minimax-m3"
      ],
      "how": {
        "en": [
          "A 2.74T-total / 66B-active natively multimodal MoE with a 1M-token context.",
          "MSA2 runs in all attention layers: shared-KV MQA, 16-token blocks, a compressed 16-head indexer and 2-layer lookahead.",
          "MFlashKV offloads cold KV history to SSD and overlaps reads with computation; QAT matches FP4/FP8 serving precision.",
          "Post-training trains 28 domain-specialized RL experts in parallel, then consolidates them with MOPD."
        ],
        "zh": [
          "2.74T 总参 / 66B 激活的原生多模态 MoE，1M token 上下文。",
          "MSA2 用于所有注意力层：共享 KV MQA、16-token 块、16 头压缩索引器与 2 层前瞻。",
          "MFlashKV 把冷 KV 历史卸载到 SSD，并让读取与计算重叠；QAT 与服务时 FP4/FP8 精度对齐。",
          "后训练并行训练 28 个领域专用 RL 专家，再用 MOPD 合并。"
        ]
      },
      "tradeoffs": {
        "en": [
          "Serving claims are measured on specific accelerators (Ascend 950DT, Zhenwu M890).",
          "The report says expert consolidation does not always match the best expert's performance or token efficiency."
        ],
        "zh": [
          "服务声明在特定加速器上测得（Ascend 950DT、Zhenwu M890）。",
          "报告称专家合并并不总能达到最佳专家的性能或 token 效率。"
        ]
      },
      "graphNode": "minimax-m4"
    },
    {
      "id": "glm45",
      "term": "GLM-4.5",
      "aliases": [
        "GLM-4.5",
        "ARC"
      ],
      "type": "model",
      "category": "reasoning",
      "lab": "glm",
      "model": "GLM-4.5",
      "year": 2025,
      "module": "03-lab-architectures/06-glm",
      "source": "arxiv-abstract",
      "oneLine": {
        "en": "355B/32B MoE with hybrid thinking/direct reasoning, 23T tokens, and RL post-training.",
        "zh": "355B/32B MoE，混合思考/直接推理，23T token，RL 后训练。"
      },
      "why": {
        "en": "The ARC convergence: one model for agentic, reasoning and coding workloads.",
        "zh": "ARC 收敛：一个模型服务智能体、推理与编码负载。"
      },
      "detail": {
        "en": "GLM-4.5 frames its focus as Agentic, Reasoning and Coding, with a hybrid reasoning mode.",
        "zh": "GLM-4.5 把重点定位为智能体、推理与编码，并提供混合推理模式。"
      },
      "related": [
        "qwen3",
        "llama-nemotron",
        "glm5"
      ],
      "how": {
        "en": [
          "A 355B/32B MoE with hybrid thinking/direct reasoning modes.",
          "23T tokens of pretraining plus RL post-training focused on agentic, reasoning and coding tasks."
        ],
        "zh": []
      },
      "tradeoffs": {
        "en": [
          "The abstract does not detail attention internals.",
          "ARC benchmark gains are lab-reported."
        ],
        "zh": []
      },
      "graphNode": "glm45"
    },
    {
      "id": "glm5",
      "term": "GLM-5",
      "aliases": [
        "GLM-5",
        "GLM-5.3"
      ],
      "type": "model",
      "category": "attention",
      "lab": "glm",
      "model": "GLM-5",
      "year": 2026,
      "module": "03-lab-architectures/06-glm",
      "source": "arxiv-abstract",
      "oneLine": {
        "en": "Adopts DSA from DeepSeek plus asynchronous RL infrastructure and agent RL algorithms.",
        "zh": "采纳来自 DeepSeek 的 DSA，并加入异步 RL 基础设施与智能体 RL 算法。"
      },
      "why": {
        "en": "A named cross-lab attention adoption: GLM chose DeepSeek's sparse attention over inventing its own.",
        "zh": "一次具名的跨实验室注意力采纳：GLM 选择 DeepSeek 稀疏注意力而非自行发明。"
      },
      "detail": {
        "en": "GLM-5's release emphasizes agentic engineering and efficient RL infrastructure rather than a new dense attention block.",
        "zh": "GLM-5 的发布强调智能体工程与高效 RL 基础设施，而非新的稠密注意力块。"
      },
      "related": [
        "dsa",
        "glm45",
        "kimi-k31"
      ],
      "how": {
        "en": [
          "GLM-5 adopts DeepSeek's DSA (sparse attention) rather than inventing its own long-context attention.",
          "The release emphasizes asynchronous RL infrastructure that decouples generation from training.",
          "Agent RL algorithms target tool-use and long-horizon agent behavior."
        ],
        "zh": [
          "GLM-5 采纳 DeepSeek 的 DSA（稀疏注意力），而非自行发明长上下文注意力。",
          "发布重点是把生成与训练解耦的异步 RL 基础设施。",
          "智能体 RL 算法面向工具使用与长程智能体行为。"
        ]
      },
      "tradeoffs": {
        "en": [
          "The abstract-level description does not define the full model internals; DSA's exact pattern comes from DeepSeek's paper.",
          "Agentic and RL claims are lab-reported."
        ],
        "zh": [
          "摘要级描述未定义完整模型内部；DSA 的精确模式来自 DeepSeek 论文。",
          "智能体与 RL 声明为实验室自述。"
        ]
      },
      "graphNode": "glm5"
    },
    {
      "id": "kimi-k15",
      "term": "Kimi K1.5",
      "aliases": [
        "Kimi K1.5",
        "K1.5"
      ],
      "type": "model",
      "category": "reasoning",
      "lab": "moonshot",
      "model": "Kimi K1.5",
      "year": 2025,
      "module": "03-lab-architectures/07-moonshot",
      "source": "arxiv-abstract",
      "oneLine": {
        "en": "RL scaling for reasoning without MCTS, value functions or process reward models.",
        "zh": "无需 MCTS、价值函数或过程奖励模型的推理 RL 扩展。"
      },
      "why": {
        "en": "Concurrent with R1, it showed minimalist RL plus long context is enough for o1-level reasoning.",
        "zh": "与 R1 同期，表明极简 RL 加长上下文足以达到 o1 级推理。"
      },
      "detail": {
        "en": "K1.5 also introduced long2short methods that distill long-CoT capability into short-CoT models.",
        "zh": "K1.5 还引入 long2short 方法，把长 CoT 能力蒸馏进短 CoT 模型。"
      },
      "related": [
        "grpo",
        "deepseek-r1",
        "kimi-k2"
      ],
      "how": {
        "en": [
          "Scale RL for reasoning without MCTS, value functions or process reward models.",
          "Use long2short methods to distill long-CoT behavior into short-CoT models."
        ],
        "zh": []
      },
      "tradeoffs": {
        "en": [
          "Reward and data quality dominate results.",
          "RL compute is large."
        ],
        "zh": []
      },
      "graphNode": "kimi-k15"
    },
    {
      "id": "kimi-k2",
      "term": "Kimi K2",
      "aliases": [
        "Kimi K2",
        "K2",
        "MuonClip"
      ],
      "type": "model",
      "category": "moe",
      "lab": "moonshot",
      "model": "Kimi K2",
      "year": 2025,
      "module": "03-lab-architectures/07-moonshot",
      "source": "arxiv-abstract",
      "oneLine": {
        "en": "1T/32B MoE with MuonClip (Muon + QK-clip), trained on 15.5T tokens with zero loss spike.",
        "zh": "1T/32B MoE，使用 MuonClip（Muon + QK-clip），15.5T token 训练且零 loss spike。"
      },
      "why": {
        "en": "An optimizer-level fix for attention instability at trillion-parameter scale.",
        "zh": "面向万亿参数规模注意力不稳定的优化器级修复。"
      },
      "detail": {
        "en": "K2 also pairs a large-scale agentic data-synthesis pipeline with joint RL.",
        "zh": "K2 还把大规模智能体数据合成流水线与联合 RL 结合。"
      },
      "related": [
        "muon",
        "moe",
        "kimi-k3"
      ],
      "how": {
        "en": [
          "1T/32B MoE with MuonClip (Muon + QK-clip) for stable training.",
          "Pretrain on 15.5T tokens, then agentic data synthesis + joint RL."
        ],
        "zh": []
      },
      "tradeoffs": {
        "en": [
          "Optimizer tuning is nontrivial.",
          "The zero-loss-spike claim is self-reported."
        ],
        "zh": []
      },
      "graphNode": "kimi-k2"
    },
    {
      "id": "kimi-linear",
      "term": "Kimi Linear / KDA",
      "aliases": [
        "Kimi Linear",
        "KDA",
        "Kimi Delta Attention"
      ],
      "type": "model",
      "category": "efficiency",
      "lab": "moonshot",
      "model": "Kimi Linear",
      "year": 2025,
      "module": "03-lab-architectures/07-moonshot",
      "source": "arxiv-abstract",
      "oneLine": {
        "en": "KDA linear attention hybridized with MLA; claims to outperform full attention under fair comparison.",
        "zh": "KDA 线性注意力与 MLA 混合；声称在公平比较下优于全注意力。"
      },
      "why": {
        "en": "The strongest linear-attention quality claim, with 75% KV-cache reduction and up to 6× decode at 1M.",
        "zh": "最强的线性注意力质量主张，1M 下 KV 缓存减少 75%、解码最高 6×。"
      },
      "detail": {
        "en": "KDA extends Gated DeltaNet with finer-grained gating; K3 later inherits KDA and improves its decay parameterization.",
        "zh": "KDA 用更细粒度门控扩展 Gated DeltaNet；K3 后来继承 KDA 并改进其衰减参数化。"
      },
      "related": [
        "linear-attn",
        "mla",
        "kimi-k3"
      ],
      "how": {
        "en": [
          "KDA extends Gated DeltaNet with finer-grained gating.",
          "Hybridize KDA linear layers with MLA global layers; report 75% KV reduction and up to 6x decode at 1M."
        ],
        "zh": []
      },
      "tradeoffs": {
        "en": [
          "The 'outperforms full attention' claim depends on the comparison protocol.",
          "Linear attention still trades exact recall."
        ],
        "zh": []
      },
      "graphNode": "kimi-linear"
    },
    {
      "id": "kimi-k25",
      "term": "Kimi K2.5",
      "aliases": [
        "Kimi K2.5",
        "K2.5",
        "Agent Swarm"
      ],
      "type": "model",
      "category": "agentic",
      "lab": "moonshot",
      "model": "Kimi K2.5",
      "year": 2026,
      "module": "03-lab-architectures/07-moonshot",
      "source": "arxiv-abstract",
      "oneLine": {
        "en": "Joint text-vision pretraining/SFT/RL plus Agent Swarm parallel orchestration.",
        "zh": "文本-视觉联合预训练/SFT/RL，加上 Agent Swarm 并行编排。"
      },
      "why": {
        "en": "Pushes multimodality into the RL loop and treats agent orchestration as a model capability.",
        "zh": "把多模态推进 RL 循环，并把智能体编排视为模型能力。"
      },
      "detail": {
        "en": "Agent Swarm dynamically decomposes tasks into heterogeneous sub-problems; the paper reports up to 4.5× latency reduction.",
        "zh": "Agent Swarm 动态把任务分解为异构子问题；论文报告最高 4.5× 延迟降低。"
      },
      "related": [
        "gemini",
        "kimi-k3",
        "agentic-rl"
      ],
      "how": {
        "en": [
          "Joint text-vision pre-training, zero-vision SFT and joint text-vision RL keep both modalities in one optimization loop.",
          "Agent Swarm decomposes a task into heterogeneous sub-problems and runs them concurrently.",
          "The paper reports up to 4.5x latency reduction over single-agent baselines."
        ],
        "zh": [
          "文本-视觉联合预训练、zero-vision SFT 与联合文本-视觉 RL 把两种模态放在同一优化循环中。",
          "Agent Swarm 把任务分解为异构子问题并并发执行。",
          "论文报告相对单智能体基线最高 4.5x 延迟降低。"
        ]
      },
      "tradeoffs": {
        "en": [
          "Agent Swarm is an orchestration layer; its behavior depends on the harness and task decomposition.",
          "Latency and capability numbers are self-reported."
        ],
        "zh": [
          "Agent Swarm 是编排层；其行为依赖 harness 与任务分解。",
          "延迟与能力数字为实验室自述。"
        ]
      }
    },
    {
      "id": "kimi-k3",
      "term": "Kimi K3",
      "aliases": [
        "Kimi K3",
        "K3",
        "AttnRes",
        "Stable LatentMoE"
      ],
      "type": "model",
      "category": "architecture",
      "lab": "moonshot",
      "model": "Kimi K3",
      "year": 2026,
      "module": "03-lab-architectures/07-moonshot",
      "source": "arxiv-pdf",
      "oneLine": {
        "en": "2.8T/104B MoE: 69 KDA + 24 Gated MLA, Attention Residuals, Stable LatentMoE, ~2.5× scaling efficiency over K2.",
        "zh": "2.8T/104B MoE：69 KDA + 24 Gated MLA、Attention Residuals、Stable LatentMoE，相对 K2 约 2.5× 扩展效率。"
      },
      "why": {
        "en": "The largest open model in the curriculum, and the convergence of Moonshot's scale, KDA and MoE research lines.",
        "zh": "本课程最大的开源模型，也是 Moonshot 规模、KDA 与 MoE 研究线的汇合。"
      },
      "detail": {
        "en": "K3 activates 16 of 896 latent experts, uses SiTU-GLU and Quantile Balancing, and trains MoonViT-V2 from scratch.",
        "zh": "K3 激活 896 个潜在专家中的 16 个，使用 SiTU-GLU 与 Quantile Balancing，并从零训练 MoonViT-V2。"
      },
      "related": [
        "attn-res",
        "stable-latentmoe",
        "situ-glu",
        "kimi-linear",
        "kimi-k31"
      ],
      "how": {
        "en": [
          "2.8T total / 104B active MoE with 93 layers (1 dense) and a 1M-token context.",
          "Each block is 3 KDA layers followed by 1 Gated MLA layer; KDA is a linear-attention delta-rule recurrence with a lower-bounded decay.",
          "Attention Residuals let each layer attention-weight the embedding and preceding layer outputs, extending information flow across depth.",
          "Stable LatentMoE routes 16 of 896 experts in a 3,584-d latent space, with RMSNorm, SiTU-GLU and Quantile Balancing.",
          "MoonViT-V2 is trained from scratch with next-token prediction; per-head Muon orthogonalizes each head's Q/K/V block."
        ],
        "zh": [
          "2.8T 总参 / 104B 激活 MoE，93 层（1 层稠密），1M token 上下文。",
          "每个块是 3 个 KDA 层后接 1 个 Gated MLA 层；KDA 是带下界衰减的线性注意力 delta-rule 递推。",
          "Attention Residuals 让每层对 embedding 与前序层输出做注意力加权，把信息流扩展到深度轴。",
          "Stable LatentMoE 在 3,584 维潜在空间中路由 896 个专家中的 16 个，并用 RMSNorm、SiTU-GLU 与 Quantile Balancing 稳定。",
          "MoonViT-V2 从零用下一 token 预测训练；per-head Muon 对每个头的 Q/K/V 块分别正交化。"
        ]
      },
      "tradeoffs": {
        "en": [
          "The ~2.5x scaling-efficiency claim is a fitted scaling-law result, not an independent reproduction.",
          "The report says K3 still trails Claude Fable 5 and GPT-5.6 Sol overall."
        ],
        "zh": [
          "约 2.5x 扩展效率是拟合缩放律结果，并非独立复现。",
          "报告称 K3 总体仍落后 Claude Fable 5 与 GPT-5.6 Sol。"
        ]
      },
      "graphNode": "kimi-k3"
    },
    {
      "id": "kimi-k31",
      "term": "Kimi K3.1 Pro",
      "aliases": [
        "Kimi K3.1 Pro",
        "K3.1 Pro",
        "Gated DSA"
      ],
      "type": "model",
      "category": "attention",
      "lab": "moonshot",
      "model": "Kimi K3.1 Pro",
      "year": 2026,
      "module": "03-lab-architectures/07-moonshot",
      "source": "model-card",
      "oneLine": {
        "en": "Post-trained from K3 with joint RL over hundreds of domains; replaces 24 Gated MLA layers with Gated DSA.",
        "zh": "从 K3 出发用跨数百领域的联合 RL 后训练；把 24 个 Gated MLA 层替换为 Gated DSA。"
      },
      "why": {
        "en": "A direct cross-lab adoption of DeepSeek sparse attention, plus a post-training-heavy release strategy.",
        "zh": "对 DeepSeek 稀疏注意力的直接跨实验室采纳，加上以后训练为重点的发布策略。"
      },
      "detail": {
        "en": "Same 2.8T/104B and 1M context; Gated DSA uses 32 index heads, head dim 128 and Top-K 2048.",
        "zh": "同样 2.8T/104B 与 1M 上下文；Gated DSA 使用 32 个索引头、头维 128、Top-K 2048。"
      },
      "related": [
        "dsa",
        "kimi-k3",
        "glm5"
      ],
      "how": {
        "en": [
          "Post-trained from Kimi K3 with large-scale joint RL across hundreds of downstream domains.",
          "Keeps K3's 69 KDA layers but replaces the 24 dense Gated MLA global layers with Gated DSA.",
          "Gated DSA uses 32 index heads, head dimension 128 and Top-K 2048.",
          "Same 2.8T/104B, 1M context and MXFP4/MXFP8 quantization-aware training."
        ],
        "zh": [
          "从 Kimi K3 出发，用跨数百个下游领域的大规模联合 RL 后训练。",
          "保留 K3 的 69 个 KDA 层，但把 24 个稠密 Gated MLA 全局层替换为 Gated DSA。",
          "Gated DSA 使用 32 个索引头、头维 128、Top-K 2048。",
          "同样 2.8T/104B、1M 上下文与 MXFP4/MXFP8 量化感知训练。"
        ]
      },
      "tradeoffs": {
        "en": [
          "K3.1 Pro is model-card sourced only; there is no paper to verify its internals.",
          "The benchmark table mixes official leaderboard, release-blog and internal H20 runs."
        ],
        "zh": [
          "K3.1 Pro 仅来自模型卡；没有论文可验证其内部。",
          "基准表混合了官方榜单、发布博客与内部 H20 运行。"
        ]
      },
      "graphNode": "kimi-k31"
    },
    {
      "id": "mla",
      "term": "MLA",
      "aliases": [
        "Multi-head Latent Attention",
        "MLA",
        "low-rank KV"
      ],
      "type": "component",
      "category": "attention",
      "lab": "deepseek",
      "model": "DeepSeek-V2",
      "year": 2024,
      "module": "03-lab-architectures/02-deepseek",
      "source": "arxiv-abstract",
      "oneLine": {
        "en": "Cache a tiny low-rank KV latent and reconstruct K/V on the fly.",
        "zh": "缓存微小的低秩 KV 潜变量，并在计算时重建 K/V。"
      },
      "why": {
        "en": "The biggest attention-cache redesign since GQA, adopted by Kimi K2/K3 and others.",
        "zh": "自 GQA 以来最大的注意力缓存重设计，被 Kimi K2/K3 等采纳。"
      },
      "detail": {
        "en": "A decoupled RoPE key path keeps position information outside the compressed latent; absorption folds up-projections into Q/output.",
        "zh": "解耦的 RoPE key 路径把位置信息留在压缩潜变量之外；吸收技巧把上投影折进 Q/输出。"
      },
      "related": [
        "deepseek-v2",
        "deepseek-v3",
        "rope"
      ],
      "how": {
        "en": [
          "Compress the joint K/V representation into a small latent c_KV and cache only that latent.",
          "Reconstruct per-head K and V on the fly with up-projections; absorb those projections into Q/output so decode never materializes full K/V.",
          "Keep a small decoupled RoPE key path so position information survives the low-rank compression."
        ],
        "zh": [
          "把联合 K/V 表示压缩为小潜变量 c_KV，只缓存该潜变量。",
          "计算时用上投影重建各头 K/V；把上投影吸收进 Q/输出，使解码不必物化完整 K/V。",
          "保留一条小的解耦 RoPE key 路径，让位置信息在低秩压缩后仍能保留。"
        ]
      },
      "tradeoffs": {
        "en": [
          "Absorption is exact only when the same linear map is applied consistently; RoPE must be decoupled rather than absorbed.",
          "The latent width is a quality/cache trade-off; too small loses capacity."
        ],
        "zh": [
          "吸收技巧要求同一线性映射一致应用；RoPE 必须解耦而不能直接吸收。",
          "潜变量宽度是质量/缓存的权衡；过小会损失容量。"
        ]
      },
      "graphNode": "deepseek-v2"
    },
    {
      "id": "dsa",
      "term": "DSA",
      "aliases": [
        "DeepSeek Sparse Attention",
        "DSA",
        "sparse attention"
      ],
      "type": "component",
      "category": "attention",
      "lab": "deepseek",
      "model": "DeepSeek-V3.2",
      "year": 2025,
      "module": "03-lab-architectures/02-deepseek",
      "source": "arxiv-abstract",
      "oneLine": {
        "en": "A sparse attention that reduces long-context compute while preserving quality.",
        "zh": "一种在保持质量的同时降低长上下文计算的稀疏注意力。"
      },
      "why": {
        "en": "DeepSeek's compute-axis complement to MLA, later adopted by GLM-5 and Kimi K3.1 Pro.",
        "zh": "DeepSeek 在计算轴上对 MLA 的补充，后被 GLM-5 与 Kimi K3.1 Pro 采纳。"
      },
      "detail": {
        "en": "The abstract names DSA and its effect but not the exact sparse pattern; consult the PDF for the mechanism.",
        "zh": "摘要命名了 DSA 及其效果，但未给出精确稀疏模式；具体机制请参阅 PDF。"
      },
      "related": [
        "deepseek-v32",
        "glm5",
        "kimi-k31"
      ],
      "how": {
        "en": [
          "A lightweight indexer scores KV blocks and selects a sparse subset for each query.",
          "The main attention runs exact softmax only over the selected blocks.",
          "DSA was introduced with V3.2's scaled RL and agentic task-synthesis pipeline."
        ],
        "zh": [
          "轻量索引器为每个查询对 KV 块打分并选择稀疏子集。",
          "主注意力只在选中块上运行精确 softmax。",
          "DSA 与 V3.2 的规模化 RL 和智能体任务合成流水线一起引入。"
        ]
      },
      "tradeoffs": {
        "en": [
          "The V3.2 abstract names DSA but does not define its exact sparse pattern; consult the PDF.",
          "Sparse selection can miss context; quality depends on the indexer."
        ],
        "zh": [
          "V3.2 摘要命名了 DSA，但未定义精确稀疏模式；请参阅 PDF。",
          "稀疏选择可能漏掉上下文；质量依赖索引器。"
        ]
      },
      "graphNode": "deepseek-v32"
    },
    {
      "id": "csa-hca",
      "term": "CSA + HCA",
      "aliases": [
        "Compressed Sparse Attention",
        "Heavily Compressed Attention",
        "CSA",
        "HCA"
      ],
      "type": "component",
      "category": "attention",
      "lab": "deepseek",
      "model": "DeepSeek-V4",
      "year": 2026,
      "module": "03-lab-architectures/02-deepseek",
      "source": "arxiv-abstract",
      "oneLine": {
        "en": "A hybrid of compressed sparse attention and heavily compressed attention for 1M context.",
        "zh": "压缩稀疏注意力与重度压缩注意力的混合，用于 1M 上下文。"
      },
      "why": {
        "en": "Cuts V4's 1M-token inference to 27% FLOPs and 10% KV cache of V3.2.",
        "zh": "把 V4 的 1M token 推理降到 V3.2 的 27% FLOPs 与 10% KV 缓存。"
      },
      "detail": {
        "en": "The abstract names the two mechanisms but not their exact definitions; the V4 PDF is the source for details.",
        "zh": "摘要命名了两种机制但未给出精确定义；细节以 V4 PDF 为准。"
      },
      "related": [
        "deepseek-v4",
        "csa2"
      ],
      "graphNode": "deepseek-v4",
      "how": {
        "en": [
          "CSA compresses the sequence into sparse blocks; HCA applies heavier compression for long-context efficiency.",
          "V4 runs both in a hybrid, so different layers can trade retrieval detail against compression.",
          "At 1M tokens, V4-Pro needs 27% of V3.2's single-token FLOPs and 10% of its KV cache."
        ],
        "zh": [
          "CSA 把序列压缩为稀疏块；HCA 施加更重的压缩以提升长上下文效率。",
          "V4 以混合方式运行两者，使不同层可在检索细节与压缩之间权衡。",
          "在 1M token 下，V4-Pro 只需 V3.2 单 token FLOPs 的 27% 与 KV 缓存的 10%。"
        ]
      },
      "tradeoffs": {
        "en": [
          "The abstract names the mechanisms but not their exact definitions; consult the V4 PDF.",
          "The efficiency numbers are lab-reported."
        ],
        "zh": [
          "摘要命名了机制但未给出精确定义；请参阅 V4 PDF。",
          "效率数字为实验室自述。"
        ]
      }
    },
    {
      "id": "csa2",
      "term": "CSA2",
      "aliases": [
        "Compressed Sparse Attention 2",
        "CSA2",
        "cross-layer KV reuse"
      ],
      "type": "component",
      "category": "attention",
      "lab": "deepseek",
      "model": "DeepSeek-V4.1-Flash",
      "year": 2026,
      "module": "03-lab-architectures/02-deepseek",
      "source": "arxiv-pdf",
      "oneLine": {
        "en": "Adds cross-layer KV and index reuse to CSA via Full / Reindex / Reuse modes.",
        "zh": "通过 Full / Reindex / Reuse 三种模式，为 CSA 加入跨层 KV 与索引复用。"
      },
      "why": {
        "en": "Compresses the layer dimension, helping cut global KV to 890 B/token.",
        "zh": "压缩层维度，帮助把全局 KV 降到 890 B/token。"
      },
      "detail": {
        "en": "A hierarchical sparse indexer restricts deeper indexers to a candidate pool built by the first Full-mode layer.",
        "zh": "分层稀疏索引器把更深索引器限制在首个 Full 模式层构建的候选池内。"
      },
      "related": [
        "deepseek-v41",
        "csa-hca",
        "ced"
      ],
      "how": {
        "en": [
          "Each layer is statically assigned Full, Reindex, or Reuse mode.",
          "Full computes main KV, indexer keys, and fresh Top-K indices; Reindex reuses main KV/indexer K but rescores; Reuse reuses both KV and indices without running the indexer.",
          "A hierarchical sparse indexer restricts deeper decoder indexers to a candidate pool built by the first Full-mode layer."
        ],
        "zh": [
          "每层被静态指定为 Full、Reindex 或 Reuse 模式。",
          "Full 计算主 KV、索引器 key 与新 Top-K；Reindex 复用主 KV/索引器 K 但重新打分；Reuse 连索引一起复用，不运行索引器。",
          "分层稀疏索引器把更深的解码器索引器限制在首个 Full 模式层构建的候选池内。"
        ]
      },
      "tradeoffs": {
        "en": [
          "Cross-layer reuse assumes later layers can tolerate another layer's KV; the report flags selection errors as a robustness boundary.",
          "The layer schedule is static, so it must be tuned per model."
        ],
        "zh": [
          "跨层复用假设后续层能容忍其他层的 KV；报告把选择误差列为鲁棒性边界。",
          "层调度是静态的，需要按模型调优。"
        ]
      },
      "graphNode": "deepseek-v41"
    },
    {
      "id": "ced",
      "term": "CED",
      "aliases": [
        "Causal Encoder–Decoder",
        "Causal Encoder-Decoder",
        "CED"
      ],
      "type": "component",
      "category": "efficiency",
      "lab": "deepseek",
      "model": "DeepSeek-V4.1-Flash",
      "year": 2026,
      "module": "03-lab-architectures/02-deepseek",
      "source": "arxiv-pdf",
      "oneLine": {
        "en": "The lower 20 of 40 layers form an encoder; decoder global KV is projected from its final hidden state.",
        "zh": "40 层中的下 20 层构成编码器；解码器全局 KV 从其最终隐藏状态投影。"
      },
      "why": {
        "en": "Prefill runs only half the layers, activating 8B vs 16B during decode.",
        "zh": "预填充只跑一半层，激活 8B 而解码 16B。"
      },
      "detail": {
        "en": "Local SWA still runs layer-wise; SWA Bounded Replay limits the extra work to the last n_win tokens.",
        "zh": "局部 SWA 仍逐层运行；SWA Bounded Replay 把额外工作限制在最后 n_win 个 token。"
      },
      "related": [
        "deepseek-v41",
        "swa-replay",
        "csa2"
      ],
      "how": {
        "en": [
          "The 40-layer backbone is split into a 20-layer causal encoder and a 20-layer decoder.",
          "Decoder global KV is projected from the encoder's final hidden state with layer-dependent weights, so prefill runs only the encoder half.",
          "SWA remains layer-wise; Decoder SWA Bounded Replay limits the extra work to the last n_win tokens."
        ],
        "zh": [
          "40 层主干拆成 20 层因果编码器与 20 层解码器。",
          "解码器全局 KV 用逐层权重从编码器最终隐藏状态投影，因此预填充只跑编码器一半。",
          "SWA 仍逐层计算；Decoder SWA Bounded Replay 把额外工作限制在最后 n_win 个 token。"
        ]
      },
      "tradeoffs": {
        "en": [
          "Bounded replay produces approximate SWA state, not a mathematically identical full forward.",
          "The speedup depends on input-heavy workloads; short prompts benefit less."
        ],
        "zh": [
          "Bounded replay 产生近似 SWA 状态，而非数学上等同于完整前向。",
          "加速依赖输入密集负载；短 prompt 收益较小。"
        ]
      },
      "graphNode": "deepseek-v41"
    },
    {
      "id": "swa-replay",
      "term": "SWA Bounded Replay",
      "aliases": [
        "SWA Bounded Replay",
        "bounded replay",
        "SWA replay"
      ],
      "type": "component",
      "category": "efficiency",
      "lab": "deepseek",
      "model": "DeepSeek-V4.1-Flash",
      "year": 2026,
      "module": "03-lab-architectures/02-deepseek",
      "source": "arxiv-pdf",
      "oneLine": {
        "en": "Replays only the last n_win tokens to reconstruct missing sliding-window KV.",
        "zh": "只 replay 最后 n_win 个 token 来重建缺失的滑动窗口 KV。"
      },
      "why": {
        "en": "Lets SWA KV leave the persistent cache, cutting persistent KV to ~1/8 of V4-Flash.",
        "zh": "让 SWA KV 离开持久缓存，把持久 KV 降到 V4-Flash 的约 1/8。"
      },
      "detail": {
        "en": "The reconstructed state is approximate; the model simulates the same replay during post-training for adaptation.",
        "zh": "重建状态是近似的；模型在后训练中模拟同样的 replay 以适配。"
      },
      "related": [
        "ced",
        "deepseek-v41"
      ],
      "graphNode": "deepseek-v41",
      "how": {
        "en": [
          "V4.1 stops persisting SWA KV, which previously occupied nearly half of the persistent cache.",
          "SWA KV moves to a short-TTL host DRAM pool; global KV stays in the persistent cache for at least 72 hours.",
          "On a miss, SWA Bounded Replay replays only the last n_win tokens and truncates attention to that segment."
        ],
        "zh": [
          "V4.1 不再持久化 SWA KV，而它此前占了持久缓存近一半。",
          "SWA KV 移到短 TTL 的 host DRAM 池；全局 KV 在持久缓存中至少保留 72 小时。",
          "未命中时，SWA Bounded Replay 只 replay 最后 n_win 个 token，并把注意力截断到该段。"
        ]
      },
      "tradeoffs": {
        "en": [
          "The reconstructed SWA state is approximate, not mathematically identical to a full forward pass.",
          "Quality evidence is internal; edge cases at cache-resumption boundaries remain a risk."
        ],
        "zh": [
          "重建的 SWA 状态是近似的，并非数学上等同于完整前向。",
          "质量证据为内部评测；缓存恢复边界处的边缘情形仍有风险。"
        ]
      }
    },
    {
      "id": "msa2",
      "term": "MSA2",
      "aliases": [
        "MiniMax Sparse Attention 2",
        "MSA2"
      ],
      "type": "component",
      "category": "attention",
      "lab": "minimax",
      "model": "MiniMax-M4",
      "year": 2026,
      "module": "03-lab-architectures/05-minimax",
      "source": "technical-report-pdf",
      "oneLine": {
        "en": "Shared-KV MQA, 16-token blocks, compressed indexer and 2-layer lookahead.",
        "zh": "共享 KV MQA、16-token 块、压缩索引器与 2 层前瞻。"
      },
      "why": {
        "en": "A hardware-co-designed sparse attention: 4× smaller KV than MSA and up to 8× FP8 decode kernel throughput.",
        "zh": "硬件协同设计的稀疏注意力：KV 比 MSA 小 4×，FP8 解码内核吞吐最高 8×。"
      },
      "detail": {
        "en": "MSA2 is the attention mechanism in the 2.74T MiniMax-M4 model, paired with MFlashKV for SSD-backed KV history. It follows MSA (the M3 mechanism) and pushes the same two-branch idea toward shared-KV MQA and finer blocks.",
        "zh": "MSA2 是 2.74T MiniMax-M4 模型中的注意力机制，并与 MFlashKV 搭配，把 KV 历史放到 SSD。它延续 MSA（M3 的机制），把同一双分支思路推向共享 KV 的 MQA 与更细的块。"
      },
      "related": [
        "minimax-m4",
        "mflashkv",
        "minimax-m3"
      ],
      "how": {
        "en": [
          "Start from the bottleneck: long-horizon agents keep growing the KV cache while HBM capacity and bandwidth stay fixed. MSA2 is designed as a memory-hierarchy mechanism, not just a smaller attention matrix.",
          "Shared-KV MQA: 128 query heads share one 256-dimensional KV vector per layer. RoPE is applied to 64 dimensions; the value uses the 192 non-rotary dimensions, avoiding inverse-rotation rounding in low precision.",
          "Fine-grained block sparsity: each query selects 128 blocks of 16 tokens (2,048-token budget), 8x finer than MSA's 128-token blocks. A 16-token x 256-dim x 8-bit block is exactly a 4 KiB SSD page.",
          "Compressed multi-head indexer: 16 index query heads share one key head (dim 128); every four consecutive index keys are pooled into one representative key by a learned query, cutting index compute and cache 4x.",
          "Indexer lookahead: layer n's block selection is computed at layer n-2 from the pre-MoE residual, creating a two-MoE-block window to overlap index scoring and KV prefetch with computation.",
          "System co-design: MFlashKV keeps cold KV history on SSD, HBM holds compressed indices and pinned blocks, and GPU-driven asynchronous I/O overlaps reads with main-branch attention."
        ],
        "zh": [
          "从瓶颈出发：长程 agent 的 KV 缓存持续增长，而 HBM 容量与带宽固定。MSA2 被当作内存层次机制设计，而不只是更小的注意力矩阵。",
          "共享 KV 的 MQA：128 个查询头共享每层一个 256 维 KV 向量。RoPE 只施加在 64 维上；value 使用 192 个非旋转维，避免低精度下的逆旋转舍入误差。",
          "细粒度块稀疏：每个查询选择 128 个 16-token 块（2,048-token 预算），比 MSA 的 128-token 块细 8x。16 token x 256 维 x 8-bit 恰好是一个 4 KiB SSD 页。",
          "压缩多头索引器：16 个索引查询头共享一个 key 头（维 128）；每 4 个连续索引 key 由可学习查询池化为一个代表 key，把索引计算与缓存削减 4x。",
          "索引器前瞻：层 n 的块选择在层 n-2 用 MoE 前残差计算，形成两个 MoE 块的窗口，让索引打分与 KV 预取和计算重叠。",
          "系统协同设计：MFlashKV 把冷 KV 历史放在 SSD，HBM 保留压缩索引与固定块，GPU 驱动异步 I/O 让读取与主分支注意力重叠。"
        ]
      },
      "tradeoffs": {
        "en": [
          "Selection is approximate at block granularity: indexer errors can miss relevant tokens, and the report flags sparse-selection robustness as a boundary still being characterized.",
          "The extra indexer and lookahead add implementation complexity; the measured throughput gains are specific to the report's hardware and kernels.",
          "MSA2 is documented in a technical-report PDF with no arXiv ID; the 3.98x/1.54x/4.48x/8.00x kernel numbers are lab-reported, not independently reproduced."
        ],
        "zh": [
          "选择在块粒度上是近似的：索引器误差可能漏掉相关 token，报告也把稀疏选择的鲁棒性列为仍需刻画的边界。",
          "额外的索引器与前瞻增加实现复杂度；测得的吞吐收益与报告中的硬件和内核强相关。",
          "MSA2 记录在一份没有 arXiv ID 的技术报告 PDF 中；3.98x/1.54x/4.48x/8.00x 的内核数字为实验室自述，未经独立复现。"
        ]
      },
      "graphNode": "minimax-m4"
    },
    {
      "id": "mflashkv",
      "term": "MFlashKV",
      "aliases": [
        "MFlashKV",
        "SSD KV offload",
        "KV offload"
      ],
      "type": "component",
      "category": "serving",
      "lab": "minimax",
      "model": "MiniMax-M4",
      "year": 2026,
      "module": "03-lab-architectures/05-minimax",
      "source": "technical-report-pdf",
      "oneLine": {
        "en": "Keeps complete KV histories on SSD and uses index lookahead to prefetch selected blocks.",
        "zh": "把完整 KV 历史放在 SSD，并用索引前瞻预取被选中的块。"
      },
      "why": {
        "en": "Turns HBM capacity into a scheduling problem instead of a hard limit.",
        "zh": "把 HBM 容量变成调度问题，而非硬限制。"
      },
      "detail": {
        "en": "GPU-driven async I/O overlaps SSD reads with computation; 16-token blocks align with 4 KiB SSD pages.",
        "zh": "GPU 驱动异步 I/O 让 SSD 读取与计算重叠；16-token 块对齐 4 KiB SSD 页。"
      },
      "related": [
        "minimax-m4",
        "msa2"
      ],
      "how": {
        "en": [
          "Keep complete KV histories on local or remote SSD; HBM holds compressed indices, pinned sink/local blocks, and cached historical KV.",
          "MSA2 lookahead plans reads before the target layer; the planner deduplicates, resolves hits, and reserves HBM slots.",
          "GPU-driven async I/O uses submission + completion kernels, overlapping SSD reads with computation."
        ],
        "zh": [
          "完整 KV 历史放在本地/远程 SSD；HBM 保留压缩索引、固定 sink/局部块与历史 KV 缓存。",
          "MSA2 前瞻在目标层之前规划读取；规划器去重、解析命中并预留 HBM 槽位。",
          "GPU 驱动异步 I/O 用提交+完成内核，让 SSD 读取与计算重叠。"
        ]
      },
      "tradeoffs": {
        "en": [
          "SSD latency is hidden only when lookahead has enough work to overlap; late reads wait.",
          "The design depends on 4 KiB page alignment and a fast local/remote SSD path."
        ],
        "zh": [
          "只有前瞻有足够工作可重叠时 SSD 延迟才被隐藏；迟到的读取只能等待。",
          "设计依赖 4 KiB 页对齐与快速本地/远程 SSD 路径。"
        ]
      },
      "graphNode": "minimax-m4"
    },
    {
      "id": "attn-res",
      "term": "Attention Residuals",
      "aliases": [
        "Attention Residuals",
        "AttnRes",
        "Block AttnRes"
      ],
      "type": "component",
      "category": "architecture",
      "lab": "moonshot",
      "model": "Kimi K3",
      "year": 2026,
      "module": "03-lab-architectures/07-moonshot",
      "source": "arxiv-pdf",
      "oneLine": {
        "en": "Each layer attention-weights the embedding and preceding layer outputs instead of a single residual stream.",
        "zh": "每层对 embedding 与前序层输出做注意力加权，而非单一残差流。"
      },
      "why": {
        "en": "Extends selective information flow from the sequence axis to the depth axis.",
        "zh": "把选择性信息流从序列轴扩展到深度轴。"
      },
      "detail": {
        "en": "Full AttnRes is O(L²d); Block AttnRes (8 blocks × 12 layers) reduces memory to O(Nd).",
        "zh": "完整 AttnRes 为 O(L²d)；Block AttnRes（8 块 × 12 层）把内存降到 O(Nd)。"
      },
      "related": [
        "kimi-k3",
        "transformer"
      ],
      "how": {
        "en": [
          "Each layer has a learnable pseudo-query w_l that scores the embedding and preceding layer outputs.",
          "A softmax over RMSNorm'd keys produces data-dependent weights; the layer output is their weighted sum.",
          "Block AttnRes groups layers into 8x12 blocks to reduce memory from O(Ld) to O(Nd)."
        ],
        "zh": [
          "每层有一个可学习伪查询 w_l，对 embedding 与前序层输出打分。",
          "对 RMSNorm 后的 key 做 softmax 得到数据相关权重；层输出是加权和。",
          "Block AttnRes 把层分成 8x12 块，把内存从 O(Ld) 降到 O(Nd)。"
        ]
      },
      "tradeoffs": {
        "en": [
          "Full AttnRes is O(L2d); block approximation is needed at depth.",
          "Keeping layer outputs alive increases cross-stage communication."
        ],
        "zh": [
          "完整 AttnRes 为 O(L2d)；深层需要块近似。",
          "保留层输出会增加跨阶段通信。"
        ]
      },
      "graphNode": "kimi-k3"
    },
    {
      "id": "stable-latentmoe",
      "term": "Stable LatentMoE",
      "aliases": [
        "Stable LatentMoE",
        "LatentMoE",
        "Quantile Balancing"
      ],
      "type": "component",
      "category": "moe",
      "lab": "moonshot",
      "model": "Kimi K3",
      "year": 2026,
      "module": "03-lab-architectures/07-moonshot",
      "source": "arxiv-pdf",
      "oneLine": {
        "en": "Routed experts operate in a 3,584-d latent space; RMSNorm, SiTU-GLU and Quantile Balancing stabilize 16/896 routing.",
        "zh": "路由专家在 3,584 维潜在空间运算；RMSNorm、SiTU-GLU 与 Quantile Balancing 稳定 16/896 路由。"
      },
      "why": {
        "en": "Makes extreme MoE sparsity trainable at 2.8T parameters.",
        "zh": "让极端 MoE 稀疏性在 2.8T 参数下可训练。"
      },
      "detail": {
        "en": "Two shared experts keep full width; routed experts are compact, cutting communication and weight traffic.",
        "zh": "两个共享专家保持全宽；路由专家紧凑，降低通信与权重流量。"
      },
      "related": [
        "kimi-k3",
        "situ-glu",
        "quantile-balancing",
        "moe"
      ],
      "graphNode": "kimi-k3",
      "how": {
        "en": [
          "Shared experts stay full-width; routed experts operate in a compact 3,584-d latent space.",
          "RMSNorm is inserted before the up-projection to control routed-branch scale; SiTU-GLU caps both GLU branches.",
          "Quantile Balancing sets each expert's routing bias from the global score-margin quantile, scaling to 896 experts with 16 active."
        ],
        "zh": [
          "共享专家保持全宽；路由专家在紧凑的 3,584 维潜在空间中运算。",
          "up-projection 前插入 RMSNorm 控制路由分支尺度；SiTU-GLU 对两个 GLU 分支施加软上限。",
          "Quantile Balancing 用全局分数 margin 分位数设置每个专家的路由偏置，可扩展到 896 专家、16 激活。"
        ]
      },
      "tradeoffs": {
        "en": [
          "The latent width is a capacity/communication trade-off.",
          "Quantile Balancing is an approximation from a histogram; bin width controls error."
        ],
        "zh": [
          "潜在宽度是容量/通信的权衡。",
          "Quantile Balancing 是直方图近似；bin 宽度控制误差。"
        ]
      }
    },
    {
      "id": "situ-glu",
      "term": "SiTU-GLU",
      "aliases": [
        "SiTU-GLU",
        "Sigmoid Tanh Unit GLU"
      ],
      "type": "component",
      "category": "architecture",
      "lab": "moonshot",
      "model": "Kimi K3",
      "year": 2026,
      "module": "03-lab-architectures/07-moonshot",
      "source": "arxiv-pdf",
      "oneLine": {
        "en": "A bounded GLU: β·tanh(x/β) soft-caps both the Swish gate and the up branch.",
        "zh": "有界 GLU：对 Swish 门与 up 分支都施加 β·tanh(x/β) 软上限。"
      },
      "why": {
        "en": "Controls activation outliers in low precision while preserving SwiGLU's near-origin behavior.",
        "zh": "在低精度下控制激活离群值，同时保留 SwiGLU 的近原点行为。"
      },
      "detail": {
        "en": "K3 uses β1=4 for the gate and β2=25 for the up branch, bounding |f(x)| ≤ 100.",
        "zh": "K3 门分支取 β1=4、up 分支 β2=25，使 |f(x)| ≤ 100。"
      },
      "related": [
        "stable-latentmoe",
        "swiglu",
        "kimi-k3"
      ],
      "graphNode": "kimi-k3",
      "how": {
        "en": [
          "Apply a smooth cap β·tanh(x/β) to the Swish gate and independently to the up branch.",
          "K3 uses β1=4 for the gate and β2=25 for the up branch, bounding the product by 100.",
          "Near the origin the response stays close to SwiGLU; at large magnitude it saturates instead of exploding."
        ],
        "zh": [
          "对 Swish 门与 up 分支分别施加平滑上限 β·tanh(x/β)。",
          "K3 门分支取 β1=4、up 分支 β2=25，使乘积上界为 100。",
          "近原点响应接近 SwiGLU；大数值时饱和而非爆炸。"
        ]
      },
      "tradeoffs": {
        "en": [
          "The cap limits dynamic range; β values are tuned hyperparameters.",
          "Benefits are largest in low-precision training/serving."
        ],
        "zh": [
          "上限限制了动态范围；β 是调过的超参数。",
          "收益在低精度训练/服务中最大。"
        ]
      }
    },
    {
      "id": "quantile-balancing",
      "term": "Quantile Balancing",
      "aliases": [
        "Quantile Balancing",
        "QB"
      ],
      "type": "component",
      "category": "moe",
      "lab": "moonshot",
      "model": "Kimi K3",
      "year": 2026,
      "module": "03-lab-architectures/07-moonshot",
      "source": "arxiv-pdf",
      "oneLine": {
        "en": "Set each expert's bias from the 1−k/n quantile of its score margins, estimated from a histogram.",
        "zh": "用专家分数 margin 的 1−k/n 分位数设置偏置，并由直方图估计。"
      },
      "why": {
        "en": "Auxiliary-loss-free balancing that scales to 896 experts with one all-reduce.",
        "zh": "可扩展到 896 专家、仅需一次 all-reduce 的无辅助损失均衡。"
      },
      "detail": {
        "en": "The histogram pools per-rank bin counts, so the quantile reflects the global batch at a few hundred bins per expert.",
        "zh": "直方图汇总各 rank 的 bin 计数，使分位数反映全局批次，每专家仅数百 bin。"
      },
      "related": [
        "stable-latentmoe",
        "aux-free-moe",
        "kimi-k3"
      ],
      "graphNode": "kimi-k3",
      "how": {
        "en": [
          "Use Top-(k+1) routing so the (k+1)-th score is a per-token cutoff.",
          "Set each expert bias so exactly q = mk/n token margins exceed it — the 1−k/n quantile of margins.",
          "Estimate that quantile from a global histogram of margins with one all-reduce."
        ],
        "zh": [
          "使用 Top-(k+1) 路由，使第 (k+1) 个分数成为每个 token 的截断值。",
          "设置每个专家偏置，使恰好 q = mk/n 个 token margin 超过它——即 margin 的 1−k/n 分位数。",
          "用全局 margin 直方图与一次 all-reduce 估计该分位数。"
        ]
      },
      "tradeoffs": {
        "en": [
          "Histogram estimation introduces bin-width error.",
          "The bias is frozen at inference and assumes no ties."
        ],
        "zh": [
          "直方图估计引入 bin 宽度误差。",
          "偏置在推理时冻结，并假设无并列。"
        ]
      }
    },
    {
      "id": "ngram-embed",
      "term": "N-gram embedding",
      "aliases": [
        "n-gram embedding",
        "n-gram embeddings",
        "ngram"
      ],
      "type": "component",
      "category": "architecture",
      "lab": "qwen",
      "model": "Qwen4",
      "year": 2026,
      "module": "03-lab-architectures/04-qwen",
      "source": "model-card",
      "oneLine": {
        "en": "A 20B lookup table of 10M bigrams/trigrams injected at layer 2.",
        "zh": "在第 2 层注入的 20B 参数查找表，包含 1000 万 bigram/trigram。"
      },
      "why": {
        "en": "Adds knowledge capacity without adding dense per-token FLOPs.",
        "zh": "在不增加稠密每 token FLOPs 的情况下增加知识容量。"
      },
      "detail": {
        "en": "The model card claims quality gains without extra compute or accelerator memory; the lookup/gating details are not specified.",
        "zh": "模型卡声称无额外计算或加速器内存开销即可提升质量；查找/门控细节未说明。"
      },
      "related": [
        "qwen4",
        "engram"
      ],
      "graphNode": "qwen4",
      "how": {
        "en": [
          "Add a 20B-parameter table of 10M bigrams/trigrams, injected at layer 2.",
          "The lookup path adds knowledge capacity without adding dense per-token FLOPs.",
          "The model card claims quality gains without extra compute or accelerator-memory overhead."
        ],
        "zh": [
          "加入一张 20B 参数表，包含 1000 万 bigram/trigram，注入在第 2 层。",
          "查找路径在不增加稠密每 token FLOPs 的情况下增加知识容量。",
          "模型卡声称无额外计算或加速器内存开销即可提升质量。"
        ]
      },
      "tradeoffs": {
        "en": [
          "The card does not specify the lookup/gating mechanism.",
          "The table consumes parameter memory even if it avoids dense FLOPs."
        ],
        "zh": [
          "模型卡未说明查找/门控机制。",
          "即使避免稠密 FLOPs，该表仍消耗参数内存。"
        ]
      }
    },
    {
      "id": "gated-deltanet",
      "term": "Gated DeltaNet",
      "aliases": [
        "Gated DeltaNet",
        "DeltaNet",
        "linear-attention heads"
      ],
      "type": "component",
      "category": "efficiency",
      "lab": "qwen",
      "model": "Qwen4",
      "year": 2026,
      "module": "03-lab-architectures/04-qwen",
      "source": "model-card",
      "oneLine": {
        "en": "Qwen4's gated linear-attention layer: 32 V heads, 16 QK heads, head dim 128.",
        "zh": "Qwen4 的门控线性注意力层：V 32 头、QK 16 头、头维 128。"
      },
      "why": {
        "en": "Provides 30 of Qwen4's 40 layers with fixed-state, linear-time sequence mixing.",
        "zh": "为 Qwen4 的 40 层中的 30 层提供固定状态、线性时间的序列混合。"
      },
      "detail": {
        "en": "The model card gives the head configuration but not the full recurrence; consult the Qwen4 config/model code.",
        "zh": "模型卡给出头配置但未给出完整递推；请参阅 Qwen4 config/模型代码。"
      },
      "related": [
        "qwen4",
        "linear-attn",
        "mamba"
      ],
      "graphNode": "qwen4",
      "how": {
        "en": [
          "Used in 30 of Qwen4's 40 layers as the cheap, linear-time sequence mixer.",
          "The card specifies 32 linear-attention heads for V, 16 for QK, head dimension 128.",
          "It maintains a recurrent state instead of a growing KV cache, and is interleaved with Qwen Sparse Attention."
        ],
        "zh": [
          "用于 Qwen4 40 层中的 30 层，作为廉价、线性时间的序列混合器。",
          "模型卡指定 V 32 个线性注意力头、QK 16 个、头维 128。",
          "它维护循环状态而非增长 KV 缓存，并与 Qwen Sparse Attention 交错。"
        ]
      },
      "tradeoffs": {
        "en": [
          "The model card does not give the full recurrence; consult the Qwen4 config/model code.",
          "Linear attention trades exact recall for fixed-state efficiency."
        ],
        "zh": [
          "模型卡未给出完整递推；请参阅 Qwen4 config/模型代码。",
          "线性注意力用精确召回换取固定状态效率。"
        ]
      }
    },
    {
      "id": "qwen-sparse",
      "term": "Qwen Sparse Attention",
      "aliases": [
        "Qwen Sparse Attention",
        "Qwen sparse",
        "sparse attention layer"
      ],
      "type": "component",
      "category": "attention",
      "lab": "qwen",
      "model": "Qwen4",
      "year": 2026,
      "module": "03-lab-architectures/04-qwen",
      "source": "model-card",
      "oneLine": {
        "en": "16 Q heads, 2 KV heads, head dim 256; an MQA indexer selects 512 blocks / 2048 tokens.",
        "zh": "16 个 Q 头、2 个 KV 头、头维 256；MQA 索引器选择 512 块 / 2048 token。"
      },
      "why": {
        "en": "The periodic exact layer in Qwen4's linear + sparse hybrid, at a 2,048-token budget.",
        "zh": "Qwen4 线性 + 稀疏混合中的周期性精确层，预算为 2,048 token。"
      },
      "detail": {
        "en": "The indexer uses 4 query heads and 1 shared key head (dim 128); the card does not define the block size explicitly.",
        "zh": "索引器使用 4 个查询头与 1 个共享 key 头（维 128）；模型卡未明确定义块大小。"
      },
      "related": [
        "qwen4",
        "gated-deltanet",
        "dsa"
      ],
      "graphNode": "qwen4",
      "how": {
        "en": [
          "Qwen4's periodic exact-attention layer: 16 Q heads, 2 KV heads, head dimension 256, RoPE dimension 64.",
          "An MQA indexer with 4 query heads and 1 shared key head (dim 128) selects a budget of 512 blocks or 2,048 tokens.",
          "Used in 10 of Qwen4's 40 layers."
        ],
        "zh": [
          "Qwen4 的周期性精确注意力层：16 个 Q 头、2 个 KV 头、头维 256、RoPE 维 64。",
          "MQA 索引器（4 个查询头、1 个共享 key 头，维 128）选择 512 块或 2,048 token 的预算。",
          "用于 Qwen4 40 层中的 10 层。"
        ]
      },
      "tradeoffs": {
        "en": [
          "The card does not define the block size explicitly.",
          "Sparse selection quality and the 2,048-token budget are model-card claims."
        ],
        "zh": [
          "模型卡未明确定义块大小。",
          "稀疏选择质量与 2,048-token 预算为模型卡声明。"
        ]
      }
    },
    {
      "id": "engram",
      "term": "Engram",
      "aliases": [
        "Engram",
        "conditional memory"
      ],
      "type": "component",
      "category": "architecture",
      "lab": "deepseek",
      "model": "DeepSeek-V4.1-Flash",
      "year": 2026,
      "module": "03-lab-architectures/02-deepseek",
      "source": "arxiv-pdf",
      "oneLine": {
        "en": "196B parameters of sparsely accessed conditional memory alongside the 552B backbone.",
        "zh": "在 552B 主干之外，提供 196B 参数的稀疏访问条件记忆。"
      },
      "why": {
        "en": "A separate lookup-style capacity axis, adjacent to Qwen4's n-gram embedding bet.",
        "zh": "一条独立的查找式容量轴，与 Qwen4 的 n-gram embedding 押注相邻。"
      },
      "detail": {
        "en": "The paper names the mechanism but the abstract does not detail its lookup/gating design.",
        "zh": "论文命名了该机制，但摘要未详述其查找/门控设计。"
      },
      "related": [
        "deepseek-v41",
        "ngram-embed"
      ],
      "how": {
        "en": [
          "Add 196B parameters of sparsely accessed conditional memory alongside the 552B backbone.",
          "The paper frames it as a lookup-style memory axis, not a dense FFN expansion.",
          "It is part of V4.1's attempt to add capacity without a proportional per-token compute increase."
        ],
        "zh": [
          "在 552B 主干之外加入 196B 参数的稀疏访问条件记忆。",
          "论文把它描述为查找式记忆轴，而非稠密 FFN 扩展。",
          "它是 V4.1 在不按比例增加每 token 计算的情况下增加容量的尝试。"
        ]
      },
      "tradeoffs": {
        "en": [
          "The abstract names Engram but does not detail the lookup/gating design.",
          "196B parameters still consume storage and memory bandwidth."
        ],
        "zh": [
          "摘要命名了 Engram，但未详述查找/门控设计。",
          "196B 参数仍消耗存储与内存带宽。"
        ]
      }
    },
    {
      "id": "muon",
      "term": "Muon",
      "aliases": [
        "Muon",
        "MuonClip",
        "Per-Head Muon",
        "QK-clip"
      ],
      "type": "training",
      "category": "optimizer",
      "lab": "moonshot",
      "model": "Kimi K2 / DeepSeek-V4",
      "year": 2025,
      "module": "03-lab-architectures/02-deepseek",
      "source": "arxiv-abstract",
      "oneLine": {
        "en": "An optimizer beyond AdamW that orthogonalizes matrix updates for faster, more stable training.",
        "zh": "超越 AdamW 的优化器，对矩阵更新做正交化，以更快、更稳定地训练。"
      },
      "why": {
        "en": "Two labs (Moonshot, DeepSeek) now use Muon variants at flagship scale; K3 adds per-head blocks.",
        "zh": "两家实验室（Moonshot、DeepSeek）如今在旗舰规模使用 Muon 变体；K3 增加逐头分块。"
      },
      "detail": {
        "en": "Kimi K2 pairs Muon with QK-clip (MuonClip); DeepSeek-V4 and MiniMax-M4 adopt Muon directly.",
        "zh": "Kimi K2 把 Muon 与 QK-clip 结合（MuonClip）；DeepSeek-V4 与 MiniMax-M4 直接采用 Muon。"
      },
      "related": [
        "kimi-k2",
        "deepseek-v4",
        "kimi-k3"
      ],
      "graphNode": "deepseek-v4",
      "how": {
        "en": [
          "Orthogonalize the momentum matrix with Newton–Schulz iterations before the update.",
          "Scale the update to a target RMS and use AdamW for embeddings/heads."
        ],
        "zh": []
      },
      "tradeoffs": {
        "en": [
          "Momentum and scaling need tuning.",
          "Per-head or per-matrix partitioning changes behavior."
        ],
        "zh": []
      }
    },
    {
      "id": "mopd",
      "term": "MOPD",
      "aliases": [
        "Multi-Teacher On-Policy Distillation",
        "MOPD",
        "on-policy distillation"
      ],
      "type": "training",
      "category": "post-training",
      "lab": "minimax",
      "model": "MiniMax-M4 / Kimi K3",
      "year": 2026,
      "module": "03-lab-architectures/05-minimax",
      "source": "technical-report-pdf",
      "oneLine": {
        "en": "Consolidate multiple domain-specialized RL experts into one model via on-policy distillation.",
        "zh": "通过同策略蒸馏把多个领域专用 RL 专家合并成一个模型。"
      },
      "why": {
        "en": "Lets labs scale out specialist RL, then scale in to a single general model.",
        "zh": "让实验室先横向扩展专家 RL，再纵向收敛为单一通用模型。"
      },
      "detail": {
        "en": "MiniMax-M4 consolidates 28 experts; Kimi K3 consolidates 9 (3 domains × 3 effort levels).",
        "zh": "MiniMax-M4 合并 28 个专家；Kimi K3 合并 9 个（3 领域 × 3 努力等级）。"
      },
      "related": [
        "minimax-m4",
        "kimi-k3",
        "grpo"
      ],
      "how": {
        "en": [
          "The student samples on-policy trajectories; the matching domain expert scores the same tokens under the same context.",
          "The clipped expert–student log-probability gap becomes a dense token-level advantage, optimized with CISPO.",
          "No expert rollout or full-vocabulary logits are required; MiniMax-M4 consolidates 28 experts, Kimi K3 consolidates 9."
        ],
        "zh": [
          "学生在策略上采样轨迹；对应领域专家在相同上下文下为同一批 token 打分。",
          "被裁剪的专家–学生 log-prob 差成为稠密 token 级优势，用 CISPO 优化。",
          "无需专家 rollout 或全词表 logits；MiniMax-M4 合并 28 个专家，Kimi K3 合并 9 个。"
        ]
      },
      "tradeoffs": {
        "en": [
          "Different teachers can conflict; the consolidated model does not always match the best expert.",
          "MOPD needs careful momentum/stability tuning (MiniMax reports β 0.95 → 0.80)."
        ],
        "zh": [
          "不同教师可能冲突；合并模型并不总能达到最佳专家。",
          "MOPD 需要谨慎的动量/稳定性调参（MiniMax 报告 β 0.95 → 0.80）。"
        ]
      }
    },
    {
      "id": "aux-free-moe",
      "term": "Aux-loss-free balancing",
      "aliases": [
        "auxiliary-loss-free",
        "aux-loss-free",
        "load balancing bias"
      ],
      "type": "training",
      "category": "moe",
      "lab": "deepseek",
      "model": "DeepSeek-V3",
      "year": 2024,
      "module": "03-lab-architectures/02-deepseek",
      "source": "arxiv-abstract",
      "oneLine": {
        "en": "Balance expert load with a per-expert bias control loop instead of an auxiliary gradient loss.",
        "zh": "用逐专家偏置控制回路替代辅助梯度损失来均衡专家负载。"
      },
      "why": {
        "en": "Removes a gradient-interfering hack and the coefficient-tuning problem; now the MoE default.",
        "zh": "移除干扰梯度的 hack 与系数调参问题；如今是 MoE 默认。"
      },
      "detail": {
        "en": "Overused experts get a negative bias, underused ones positive; the bias is not a trainable parameter.",
        "zh": "过载专家得到负偏置，欠载专家得到正偏置；偏置不是可训练参数。"
      },
      "related": [
        "moe",
        "deepseek-v3",
        "quantile-balancing"
      ],
      "how": {
        "en": [
          "Add a per-expert bias to router scores for top-k selection.",
          "Update the bias from recent load imbalance; do not backpropagate through it."
        ],
        "zh": []
      },
      "tradeoffs": {
        "en": [
          "Bias updates need a stable step size.",
          "Balancing does not guarantee expert specialization."
        ],
        "zh": []
      }
    },
    {
      "id": "mtp",
      "term": "MTP",
      "aliases": [
        "Multi-Token Prediction",
        "MTP"
      ],
      "type": "training",
      "category": "training",
      "lab": "deepseek",
      "model": "DeepSeek-V3",
      "year": 2024,
      "module": "03-lab-architectures/02-deepseek",
      "source": "arxiv-abstract",
      "oneLine": {
        "en": "Predict D+1 future tokens per position with extra shallow heads.",
        "zh": "用额外的浅层头在每个位置预测 D+1 个未来 token。"
      },
      "why": {
        "en": "Richer training signal and a built-in speculative-decoding draft path.",
        "zh": "更丰富的训练信号，以及内置的推测解码草稿路径。"
      },
      "detail": {
        "en": "DeepSeek-V3 uses depth 1; Kimi K3 uses a multi-token-prediction layer later fine-tuned into an EAGLE-3 draft.",
        "zh": "DeepSeek-V3 使用深度 1；Kimi K3 使用多 token 预测层，后来微调为 EAGLE-3 草稿。"
      },
      "related": [
        "deepseek-v3",
        "spec-decoding",
        "dspark"
      ],
      "how": {
        "en": [
          "Add D shallow heads that predict tokens t+2 … t+D+1.",
          "Each depth consumes the previous depth's hidden state and predicted token."
        ],
        "zh": []
      },
      "tradeoffs": {
        "en": [
          "Extra heads add training compute.",
          "The draft path is only useful if acceptance is high."
        ],
        "zh": []
      }
    },
    {
      "id": "grpo",
      "term": "GRPO",
      "aliases": [
        "Group Relative Policy Optimization",
        "GRPO"
      ],
      "type": "training",
      "category": "rl",
      "lab": "deepseek",
      "model": "DeepSeek-R1",
      "year": 2025,
      "module": "04-training-and-alignment/04-reasoning",
      "source": "arxiv-abstract",
      "oneLine": {
        "en": "PPO without a critic: normalize advantages by the mean/std of a sampled group.",
        "zh": "无 critic 的 PPO：用采样组的均值/标准差归一化优势。"
      },
      "why": {
        "en": "The key engineering trick that made RL-on-LLM tractable for reasoning.",
        "zh": "让 LLM 推理 RL 变得可处理的关键工程技巧。"
      },
      "detail": {
        "en": "Group-relative baselines remove the value network; R1 applies GRPO with accuracy/format rewards.",
        "zh": "组相对基线去掉了价值网络；R1 用准确率/格式奖励应用 GRPO。"
      },
      "related": [
        "deepseek-r1",
        "kimi-k15",
        "rlhf"
      ],
      "how": {
        "en": [
          "Sample G responses per prompt and compute each response's reward.",
          "Use the group mean/std as the baseline, eliminating the value network.",
          "Optimize the policy with group-normalized advantages plus KL/format rewards."
        ],
        "zh": [
          "每个 prompt 采样 G 个回答并计算奖励。",
          "用组均值和标准差作为基线，去掉价值网络。",
          "用组归一化优势与 KL/格式奖励优化策略。"
        ]
      },
      "tradeoffs": {
        "en": [
          "Group sampling increases rollout cost; reward design dominates behavior.",
          "GRPO is on-policy, so stale/asynchronous data needs careful handling."
        ],
        "zh": [
          "组采样增加 rollout 成本；奖励设计主导行为。",
          "GRPO 是同策略方法，陈旧/异步数据需要谨慎处理。"
        ]
      },
      "graphNode": "deepseek-r1"
    },
    {
      "id": "rlhf",
      "term": "RLHF",
      "aliases": [
        "RLHF",
        "Reinforcement Learning from Human Feedback",
        "reward model"
      ],
      "type": "training",
      "category": "alignment",
      "lab": "openai",
      "model": "InstructGPT",
      "year": 2022,
      "module": "04-training-and-alignment/03-alignment",
      "source": "arxiv-abstract",
      "oneLine": {
        "en": "SFT → reward model → PPO: align a model with human preference rankings.",
        "zh": "SFT → 奖励模型 → PPO：用人类偏好排序对齐模型。"
      },
      "why": {
        "en": "The ChatGPT recipe; it made instruction-following a first-class capability.",
        "zh": "ChatGPT 配方；它让指令遵循成为一等能力。"
      },
      "detail": {
        "en": "RLHF needs human labels and a critic; DPO later removed both from the optimization loop.",
        "zh": "RLHF 需要人工标签与 critic；DPO 后来把两者都移出优化循环。"
      },
      "related": [
        "dpo",
        "constitutional-ai",
        "grpo"
      ],
      "how": {
        "en": [
          "Supervised fine-tune, train a reward model on human rankings, then optimize the policy with PPO.",
          "A KL penalty keeps the policy near the SFT model."
        ],
        "zh": []
      },
      "tradeoffs": {
        "en": [
          "Human preference data is expensive.",
          "PPO with a critic is unstable at scale."
        ],
        "zh": []
      },
      "graphNode": "rlhf"
    },
    {
      "id": "dpo",
      "term": "DPO",
      "aliases": [
        "Direct Preference Optimization",
        "DPO"
      ],
      "type": "training",
      "category": "alignment",
      "lab": "stanford",
      "model": "DPO",
      "year": 2023,
      "module": "04-training-and-alignment/03-alignment",
      "source": "arxiv-abstract",
      "oneLine": {
        "en": "Derive the optimal RLHF policy in closed form and train directly on preference pairs.",
        "zh": "闭式推导最优 RLHF 策略，并直接在偏好对上训练。"
      },
      "why": {
        "en": "No reward model, no PPO; the default preference optimization for instruction models.",
        "zh": "无需奖励模型、无需 PPO；指令模型的默认偏好优化。"
      },
      "detail": {
        "en": "DPO is off-policy, so reasoning RL later returned to on-policy methods such as GRPO.",
        "zh": "DPO 是离策略的，因此推理 RL 后来回到 GRPO 等同策略方法。"
      },
      "related": [
        "rlhf",
        "grpo"
      ],
      "how": {
        "en": [
          "Derive the optimal RLHF policy in closed form and optimize preference pairs directly.",
          "No reward model or PPO loop is needed."
        ],
        "zh": []
      },
      "tradeoffs": {
        "en": [
          "DPO is off-policy and does not explore.",
          "Preference data quality still dominates."
        ],
        "zh": []
      },
      "graphNode": "dpo"
    },
    {
      "id": "cot",
      "term": "Chain-of-Thought",
      "aliases": [
        "Chain-of-Thought",
        "CoT",
        "chain of thought"
      ],
      "type": "training",
      "category": "reasoning",
      "lab": "google",
      "model": "CoT",
      "year": 2022,
      "module": "04-training-and-alignment/04-reasoning",
      "source": "arxiv-abstract",
      "oneLine": {
        "en": "Prompt with step-by-step examples so the model reasons before answering.",
        "zh": "用逐步示例提示，使模型在作答前推理。"
      },
      "why": {
        "en": "Proved LLMs can reason in context; later work trains the behavior with RL.",
        "zh": "证明 LLM 能在上下文中推理；后续工作用 RL 训练该行为。"
      },
      "detail": {
        "en": "CoT is inference-time and training-free; R1/K1.5 internalize long reasoning via RL.",
        "zh": "CoT 是推理时、免训练的；R1/K1.5 通过 RL 内化长推理。"
      },
      "related": [
        "deepseek-r1",
        "kimi-k15",
        "grpo"
      ],
      "how": {
        "en": [
          "Prompt the model with step-by-step examples so it externalizes intermediate reasoning.",
          "At inference, sample multiple chains and aggregate for self-consistency."
        ],
        "zh": []
      },
      "tradeoffs": {
        "en": [
          "CoT is inference-time only; it does not add capability by itself.",
          "Chains can be unfaithful to the actual computation."
        ],
        "zh": []
      },
      "graphNode": "cot"
    },
    {
      "id": "agentic-rl",
      "term": "Agentic RL",
      "aliases": [
        "agentic RL",
        "agentic reinforcement learning",
        "environment RL",
        "task synthesis"
      ],
      "type": "training",
      "category": "rl",
      "lab": "community",
      "model": "2025–2026 flagships",
      "year": 2025,
      "module": "04-training-and-alignment/04-reasoning",
      "source": "documentation",
      "oneLine": {
        "en": "Train agents in executable environments with verifiable rewards, not just preference pairs.",
        "zh": "在可执行环境中用可验证奖励训练智能体，而不只是偏好对。"
      },
      "why": {
        "en": "The 2025–26 post-training shift: environment interaction plus task synthesis for tool-use capability.",
        "zh": "2025–26 后训练转向：环境交互加任务合成，以获得工具使用能力。"
      },
      "detail": {
        "en": "DeepSeek-V3.2, Kimi K2, GLM-4.5/5 and MiniMax-M4 all pair agentic task synthesis with RL; environments range from containers to full desktops.",
        "zh": "DeepSeek-V3.2、Kimi K2、GLM-4.5/5 与 MiniMax-M4 都把智能体任务合成与 RL 结合；环境从容器到完整桌面。"
      },
      "related": [
        "grpo",
        "kimi-k25",
        "minimax-m4",
        "mopd"
      ],
      "how": {
        "en": [
          "Put the model in an executable environment with tools and a verifier.",
          "Synthesize tasks at scale and optimize on verifiable outcomes."
        ],
        "zh": []
      },
      "tradeoffs": {
        "en": [
          "Environment and verifier engineering is expensive.",
          "Reward hacking is a persistent risk."
        ],
        "zh": []
      }
    },
    {
      "id": "constitutional-ai",
      "term": "Constitutional AI",
      "aliases": [
        "Constitutional AI",
        "RLAIF",
        "AI feedback"
      ],
      "type": "training",
      "category": "alignment",
      "lab": "anthropic",
      "model": "Claude",
      "year": 2022,
      "module": "04-training-and-alignment/03-alignment",
      "source": "arxiv-abstract",
      "oneLine": {
        "en": "Align with AI feedback against a written constitution instead of only human labels.",
        "zh": "依据成文宪法、用 AI 反馈对齐，而不只依赖人工标签。"
      },
      "why": {
        "en": "Scaled preference data and introduced RLAIF; a precursor to synthetic alignment pipelines.",
        "zh": "扩展偏好数据并引入 RLAIF；是合成对齐流水线的先驱。"
      },
      "detail": {
        "en": "The model critiques and revises its own outputs against principles, then trains on the resulting preferences.",
        "zh": "模型依据原则批评并修订自身输出，再在产生的偏好上训练。"
      },
      "related": [
        "rlhf",
        "dpo",
        "nemotron4"
      ],
      "how": {
        "en": [
          "The model critiques and revises its outputs against written principles.",
          "Train on the resulting AI preferences (RLAIF)."
        ],
        "zh": []
      },
      "tradeoffs": {
        "en": [
          "The constitution encodes value choices.",
          "AI feedback can inherit model biases."
        ],
        "zh": []
      }
    },
    {
      "id": "paged-attn",
      "term": "PagedAttention",
      "aliases": [
        "PagedAttention",
        "vLLM",
        "KV paging"
      ],
      "type": "serving",
      "category": "serving",
      "lab": "berkeley",
      "model": "vLLM",
      "year": 2023,
      "module": "05-inference-and-serving/01-vllm-pagedattention",
      "source": "arxiv-abstract",
      "oneLine": {
        "en": "Store the KV cache in non-contiguous fixed-size pages mapped by a page table.",
        "zh": "把 KV 缓存存储在非连续定长页中，并由页表映射。"
      },
      "why": {
        "en": "Near-zero fragmentation and zero-copy prefix sharing; 2–4× serving throughput.",
        "zh": "近零碎片与零拷贝前缀共享；2–4× 服务吞吐。"
      },
      "detail": {
        "en": "The OS-paging analogy is the core insight; continuous batching then keeps the GPU saturated.",
        "zh": "操作系统分页类比是核心洞见；连续批处理随后保持 GPU 饱和。"
      },
      "related": [
        "radix-attn",
        "chunked-prefill"
      ],
      "how": {
        "en": [
          "Split the KV cache into fixed-size pages and map each request's logical blocks through a page table.",
          "Allocate pages on demand, so fragmentation is near zero and prefixes can share pages copy-free.",
          "Continuous batching then admits/evicts requests every decode step."
        ],
        "zh": [
          "把 KV 缓存切成定长页，并用页表映射每个请求的逻辑块。",
          "按需分配页，碎片近零，前缀可零拷贝共享页。",
          "连续批处理随后在每个解码步接入/驱逐请求。"
        ]
      },
      "tradeoffs": {
        "en": [
          "Paging adds indirection; kernel and allocator overhead matter at small batch sizes.",
          "Prefix sharing requires block-aligned common prefixes."
        ],
        "zh": [
          "分页增加间接寻址；小 batch 下内核与分配器开销明显。",
          "前缀共享要求块对齐的公共前缀。"
        ]
      },
      "graphNode": "paged-attn"
    },
    {
      "id": "radix-attn",
      "term": "RadixAttention",
      "aliases": [
        "RadixAttention",
        "SGLang",
        "radix tree KV"
      ],
      "type": "serving",
      "category": "serving",
      "lab": "berkeley",
      "model": "SGLang",
      "year": 2023,
      "module": "05-inference-and-serving/02-sglang-radixattention",
      "source": "arxiv-abstract",
      "oneLine": {
        "en": "Organize the KV cache as a radix tree of shared prefixes so common prompts reuse KV.",
        "zh": "把 KV 缓存组织为共享前缀的基数树，使公共 prompt 复用 KV。"
      },
      "why": {
        "en": "Up to 6.4× throughput on prefix-heavy workloads; complementary to PagedAttention.",
        "zh": "前缀密集负载下最高 6.4× 吞吐；与 PagedAttention 互补。"
      },
      "detail": {
        "en": "SGLang also adds a frontend DSL for structured LM programs, so cache reuse is program-aware.",
        "zh": "SGLang 还加入用于结构化 LM 程序的前端 DSL，使缓存复用感知程序结构。"
      },
      "related": [
        "paged-attn",
        "chunked-prefill"
      ],
      "how": {
        "en": [
          "Store KV cache as a radix tree keyed by shared prefixes.",
          "Requests with a common prefix reuse the cached KV instead of recomputing."
        ],
        "zh": []
      },
      "tradeoffs": {
        "en": [
          "Reuse depends on prefix overlap.",
          "Tree maintenance adds memory-management complexity."
        ],
        "zh": []
      },
      "graphNode": "radix-attn"
    },
    {
      "id": "chunked-prefill",
      "term": "Chunked prefill",
      "aliases": [
        "chunked prefill",
        "SARATHI",
        "prefill scheduling"
      ],
      "type": "serving",
      "category": "serving",
      "lab": "community",
      "model": "SARATHI",
      "year": 2023,
      "module": "05-inference-and-serving/03-scheduling-chunked-prefill",
      "source": "arxiv-abstract",
      "oneLine": {
        "en": "Split long prefills into chunks so decodes can piggyback on compute-saturated batches.",
        "zh": "把长预填充切块，使解码能搭上计算饱和的批次。"
      },
      "why": {
        "en": "Improves goodput by balancing compute-bound prefill and memory-bound decode.",
        "zh": "通过平衡计算密集预填充与内存密集解码来提升有效吞吐。"
      },
      "detail": {
        "en": "DistServe additionally disaggregates prefill and decode onto separate pools for goodput-optimized serving.",
        "zh": "DistServe 进一步把预填充与解码分离到不同资源池，做 goodput 优化服务。"
      },
      "related": [
        "paged-attn",
        "spec-decoding"
      ],
      "how": {
        "en": [
          "Split a long prefill into chunks and mix them with decode work.",
          "This keeps compute-bound prefill and memory-bound decode better balanced."
        ],
        "zh": []
      },
      "tradeoffs": {
        "en": [
          "Chunk size affects latency and throughput.",
          "Scheduling is more complex than a simple FIFO."
        ],
        "zh": []
      }
    },
    {
      "id": "spec-decoding",
      "term": "Speculative decoding",
      "aliases": [
        "speculative decoding",
        "Medusa",
        "EAGLE",
        "draft model"
      ],
      "type": "serving",
      "category": "serving",
      "lab": "community",
      "model": "Medusa / EAGLE",
      "year": 2024,
      "module": "05-inference-and-serving/04-speculative-decoding",
      "source": "arxiv-abstract",
      "oneLine": {
        "en": "Draft several future tokens cheaply, then verify them in one full-model pass.",
        "zh": "廉价草拟多个未来 token，再用一次完整模型前向验证。"
      },
      "why": {
        "en": "2.2–3.6× latency reduction without changing the output distribution.",
        "zh": "在不改变输出分布的情况下降低 2.2–3.6× 延迟。"
      },
      "detail": {
        "en": "Medusa adds extra heads; EAGLE drafts at the feature level; DSpark uses a semi-autoregressive drafter.",
        "zh": "Medusa 增加额外头；EAGLE 在特征级草拟；DSpark 使用半自回归草稿器。"
      },
      "related": [
        "mtp",
        "dspark"
      ],
      "how": {
        "en": [
          "A draft model proposes k tokens; the target verifies them in one forward pass.",
          "Accept the longest correct prefix via rejection sampling."
        ],
        "zh": []
      },
      "tradeoffs": {
        "en": [
          "Draft quality limits speedup.",
          "Verification overhead grows with draft length."
        ],
        "zh": []
      },
      "graphNode": "spec-decoding"
    },
    {
      "id": "dspark",
      "term": "DSpark",
      "aliases": [
        "DSpark",
        "semi-autoregressive drafter"
      ],
      "type": "serving",
      "category": "serving",
      "lab": "deepseek",
      "model": "DeepSeek-V4",
      "year": 2026,
      "module": "05-inference-and-serving/04-speculative-decoding",
      "source": "documentation",
      "oneLine": {
        "en": "A semi-autoregressive drafter: parallel backbone plus a light sequential head, with confidence-scheduled verification.",
        "zh": "半自回归草稿器：并行主干加轻量序列头，配置信度调度验证。"
      },
      "why": {
        "en": "DeepSeek's production drafter for V4; 60–85% per-user speedup in live traffic.",
        "zh": "DeepSeek 为 V4 的生产草稿器；真实流量下单用户加速 60–85%。"
      },
      "detail": {
        "en": "DSpark is a serving-system contribution, not a base-model architecture change; it is co-deployed with V4.",
        "zh": "DSpark 是服务系统贡献，不是基座架构改动；它与 V4 协同部署。"
      },
      "related": [
        "spec-decoding",
        "deepseek-v4",
        "mtp"
      ],
      "how": {
        "en": [
          "A parallel backbone proposes draft tokens in one pass; a light sequential head adds intra-block dependency.",
          "A confidence head estimates survival probability per draft token.",
          "A hardware-aware scheduler chooses verification length to maximize expected throughput."
        ],
        "zh": [
          "并行主干一次提出草稿 token；轻量序列头加入块内依赖。",
          "置信度头估计每个草稿 token 的存活概率。",
          "硬件感知调度器选择验证长度以最大化期望吞吐。"
        ]
      },
      "tradeoffs": {
        "en": [
          "Draft quality limits accepted length; verification still costs a full-model pass.",
          "DSpark is a serving-system component, not a base-model architecture change."
        ],
        "zh": [
          "草稿质量限制接受长度；验证仍需一次完整模型前向。",
          "DSpark 是服务系统组件，不是基座架构改动。"
        ]
      },
      "graphNode": "spec-decoding"
    },
    {
      "id": "flashinfer",
      "term": "FlashInfer",
      "aliases": [
        "FlashInfer",
        "attention engine"
      ],
      "type": "serving",
      "category": "serving",
      "lab": "community",
      "model": "FlashInfer",
      "year": 2025,
      "module": "05-inference-and-serving/05-attention-kernels",
      "source": "arxiv-abstract",
      "oneLine": {
        "en": "A customizable attention engine with optimized kernels for serving workloads.",
        "zh": "面向服务负载、带优化内核的可定制注意力引擎。"
      },
      "why": {
        "en": "Turns attention-kernel choice into a serving-system concern rather than a fixed block.",
        "zh": "把注意力内核选择变成服务系统问题，而非固定模块。"
      },
      "detail": {
        "en": "FlashInfer provides specialized kernels for prefill, decode and speculative decoding with layout awareness.",
        "zh": "FlashInfer 为预填充、解码与推测解码提供布局感知的专用内核。"
      },
      "related": [
        "flashattn",
        "spec-decoding"
      ],
      "how": {
        "en": [
          "Provide layout-aware kernels for prefill, decode and speculative decoding.",
          "Choose kernels and schedules based on the serving workload."
        ],
        "zh": []
      },
      "tradeoffs": {
        "en": [
          "Hardware-specific tuning is required.",
          "Integration complexity across engines."
        ],
        "zh": []
      }
    }
  ],
  "graph": {
    "nodes": [
      {
        "id": "attention",
        "x": 160,
        "y": 120,
        "type": "found"
      },
      {
        "id": "gpt-clm",
        "x": 300,
        "y": 60,
        "type": "found"
      },
      {
        "id": "bert-mlm",
        "x": 80,
        "y": 60,
        "type": "found"
      },
      {
        "id": "rmsnorm",
        "x": 160,
        "y": 260,
        "type": "arch"
      },
      {
        "id": "swiglu",
        "x": 300,
        "y": 200,
        "type": "arch"
      },
      {
        "id": "rope",
        "x": 80,
        "y": 200,
        "type": "arch"
      },
      {
        "id": "gqa",
        "x": 300,
        "y": 340,
        "type": "arch"
      },
      {
        "id": "moe",
        "x": 80,
        "y": 340,
        "type": "arch"
      },
      {
        "id": "mamba",
        "x": 160,
        "y": 440,
        "type": "arch"
      },
      {
        "id": "deepseek-v2",
        "x": 520,
        "y": 120,
        "type": "lab"
      },
      {
        "id": "deepseek-v3",
        "x": 660,
        "y": 80,
        "type": "lab"
      },
      {
        "id": "deepseek-r1",
        "x": 660,
        "y": 180,
        "type": "lab"
      },
      {
        "id": "deepseek-v32",
        "x": 800,
        "y": 120,
        "type": "lab"
      },
      {
        "id": "deepseek-v4",
        "x": 920,
        "y": 60,
        "type": "lab"
      },
      {
        "id": "deepseek-v41",
        "x": 1040,
        "y": 120,
        "type": "lab"
      },
      {
        "id": "qwen3",
        "x": 520,
        "y": 240,
        "type": "lab"
      },
      {
        "id": "qwen4",
        "x": 660,
        "y": 260,
        "type": "lab"
      },
      {
        "id": "nemotron-h",
        "x": 520,
        "y": 340,
        "type": "lab"
      },
      {
        "id": "minimax-01",
        "x": 380,
        "y": 400,
        "type": "lab"
      },
      {
        "id": "minimax-m3",
        "x": 520,
        "y": 460,
        "type": "lab"
      },
      {
        "id": "minimax-m4",
        "x": 660,
        "y": 460,
        "type": "lab"
      },
      {
        "id": "glm5",
        "x": 920,
        "y": 240,
        "type": "lab"
      },
      {
        "id": "glm45",
        "x": 800,
        "y": 240,
        "type": "lab"
      },
      {
        "id": "kimi-k2",
        "x": 940,
        "y": 180,
        "type": "lab"
      },
      {
        "id": "kimi-linear",
        "x": 940,
        "y": 300,
        "type": "lab"
      },
      {
        "id": "kimi-k15",
        "x": 800,
        "y": 380,
        "type": "lab"
      },
      {
        "id": "kimi-k3",
        "x": 1040,
        "y": 335,
        "type": "lab"
      },
      {
        "id": "kimi-k31",
        "x": 1040,
        "y": 440,
        "type": "lab"
      },
      {
        "id": "chinchilla",
        "x": 160,
        "y": 560,
        "type": "train"
      },
      {
        "id": "rlhf",
        "x": 300,
        "y": 620,
        "type": "train"
      },
      {
        "id": "dpo",
        "x": 160,
        "y": 680,
        "type": "train"
      },
      {
        "id": "cot",
        "x": 380,
        "y": 680,
        "type": "train"
      },
      {
        "id": "paged-attn",
        "x": 560,
        "y": 730,
        "type": "serving"
      },
      {
        "id": "radix-attn",
        "x": 720,
        "y": 730,
        "type": "serving"
      },
      {
        "id": "spec-decoding",
        "x": 880,
        "y": 700,
        "type": "serving"
      }
    ],
    "edges": [
      [
        "attention",
        "rmsnorm"
      ],
      [
        "attention",
        "swiglu"
      ],
      [
        "attention",
        "rope"
      ],
      [
        "attention",
        "gqa"
      ],
      [
        "attention",
        "moe"
      ],
      [
        "gpt-clm",
        "rmsnorm"
      ],
      [
        "gpt-clm",
        "swiglu"
      ],
      [
        "gpt-clm",
        "rope"
      ],
      [
        "gpt-clm",
        "gqa"
      ],
      [
        "gpt-clm",
        "moe"
      ],
      [
        "mamba",
        "gqa"
      ],
      [
        "rmsnorm",
        "deepseek-v3"
      ],
      [
        "swiglu",
        "deepseek-v3"
      ],
      [
        "rope",
        "deepseek-v2"
      ],
      [
        "gqa",
        "qwen3"
      ],
      [
        "moe",
        "deepseek-v3"
      ],
      [
        "moe",
        "kimi-k2"
      ],
      [
        "moe",
        "glm45"
      ],
      [
        "rope",
        "qwen3"
      ],
      [
        "deepseek-v2",
        "kimi-linear"
      ],
      [
        "mamba",
        "nemotron-h"
      ],
      [
        "mamba",
        "minimax-01"
      ],
      [
        "mamba",
        "kimi-linear"
      ],
      [
        "deepseek-v2",
        "deepseek-v3"
      ],
      [
        "deepseek-v3",
        "deepseek-r1"
      ],
      [
        "deepseek-v3",
        "deepseek-v32"
      ],
      [
        "deepseek-r1",
        "qwen3"
      ],
      [
        "deepseek-r1",
        "glm45"
      ],
      [
        "kimi-k15",
        "deepseek-r1"
      ],
      [
        "chinchilla",
        "deepseek-v3"
      ],
      [
        "chinchilla",
        "glm45"
      ],
      [
        "rlhf",
        "dpo"
      ],
      [
        "dpo",
        "deepseek-r1"
      ],
      [
        "cot",
        "deepseek-r1"
      ],
      [
        "cot",
        "kimi-k15"
      ],
      [
        "kimi-k15",
        "kimi-k2"
      ],
      [
        "kimi-k15",
        "kimi-linear"
      ],
      [
        "deepseek-v32",
        "deepseek-v4"
      ],
      [
        "deepseek-v4",
        "minimax-m3"
      ],
      [
        "deepseek-v32",
        "glm5"
      ],
      [
        "kimi-k2",
        "deepseek-v4"
      ],
      [
        "minimax-01",
        "minimax-m3"
      ],
      [
        "glm45",
        "glm5"
      ],
      [
        "gqa",
        "minimax-m3"
      ],
      [
        "deepseek-v4",
        "deepseek-v41"
      ],
      [
        "qwen3",
        "qwen4"
      ],
      [
        "minimax-m3",
        "minimax-m4"
      ],
      [
        "mamba",
        "qwen4"
      ],
      [
        "gqa",
        "qwen4"
      ],
      [
        "deepseek-v41",
        "minimax-m4"
      ],
      [
        "qwen4",
        "minimax-m4"
      ],
      [
        "deepseek-v41",
        "spec-decoding"
      ],
      [
        "kimi-k2",
        "kimi-k3"
      ],
      [
        "kimi-linear",
        "kimi-k3"
      ],
      [
        "kimi-k3",
        "kimi-k31"
      ],
      [
        "deepseek-v32",
        "kimi-k31"
      ],
      [
        "gqa",
        "paged-attn"
      ],
      [
        "paged-attn",
        "radix-attn"
      ],
      [
        "deepseek-v3",
        "spec-decoding"
      ],
      [
        "deepseek-v4",
        "spec-decoding"
      ],
      [
        "spec-decoding",
        "radix-attn"
      ]
    ]
  }
};
