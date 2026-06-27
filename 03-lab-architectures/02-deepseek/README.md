# DeepSeek — V2 (MLA), V3 (MoE+MTP), R1 (reasoning RL), V3.2 (DSA), V4 (CSA/HCA)

> **Module 3.1 ⭐** · The lab that contributed the most-copied architectural ideas of 2024–2026.
> **MLA** (V2) is the biggest attention redesign since GQA; the **aux-loss-free MoE + MTP** combo
> (V3) is the modern MoE recipe; **R1** showed pure RL (GRPO, no SFT CoT) can teach reasoning;
> **V3.2** adds **DeepSeek Sparse Attention (DSA)**; **V4** introduces a hybrid
> **CSA + HCA** attention plus **Manifold-Constrained Hyper-Connections** and the **Muon**
> optimizer, with 1M-token context at 10% of V3.2's KV cache.

**Papers (local in `./papers/`):**
- DeepSeek-AI — *DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language
  Model*, 2024. ArXiv [2405.04434](https://arxiv.org/abs/2405.04434)
- DeepSeek-AI — *DeepSeek-V3 Technical Report*, 2024. ArXiv
  [2412.19437](https://arxiv.org/abs/2412.19437)
- DeepSeek-AI — *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement
  Learning*, 2025. ArXiv [2501.12948](https://arxiv.org/abs/2501.12948)
- DeepSeek-AI — *DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models*, 2025.
  ArXiv [2512.02556](https://arxiv.org/abs/2512.02556)
- DeepSeek-AI — *DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence*,
  2026. ArXiv [2606.19348](https://arxiv.org/abs/2606.19348)
- Z. Z. Ren et al. — *DeepSeek-Prover-V2: Advancing Formal Mathematical Reasoning via
  Reinforcement Learning for Subgoal Decomposition*, 2025. ArXiv
  [2504.21801](https://arxiv.org/abs/2504.21801)

**Diagrams:**
- [MLA](../../assets/svg/deepseek-mla.svg) — the low-rank KV compression mechanism
- [MTP](../../assets/svg/deepseek-mtp.svg) — multi-token prediction

---

## TL;DR — three papers, three ideas that spread everywhere

| Paper | Headline idea | Why it mattered |
|---|---|---|
| **V2** (May 2024) | **Multi-head Latent Attention (MLA)** — cache a tiny low-rank latent instead of full K,V | ~10–20× KV-cache cut vs MHA, no quality loss; the biggest attention change since GQA (2.4) |
| **V3** (Dec 2024) | **Aux-loss-free MoE load balancing** + **Multi-Token Prediction (MTP)** + shared/fine-grained experts | The reliable MoE recipe; 671B total / 37B active, trained on ~2.8M H800-hours (remarkably cheap) |
| **R1** (Jan 2025) | **GRPO** RL *without* any SFT-on-human-CoT → emergent reasoning; then distill into small dense models | Proved reasoning can be elicited by pure RL, not imitation; reset the field's approach to reasoning |
| **V3.2** (Dec 2025) | **DeepSeek Sparse Attention (DSA)** + scaled RL framework + large-scale agentic task synthesis | First DeepSeek attention redesign since MLA; RL scaled to GPT-5-comparable reasoning (V3.2-Speciale = IMO/IOI gold) |
| **V4** (Jun 2026) | **Hybrid CSA + HCA attention** + **Manifold-Constrained Hyper-Connections (mHC)** + **Muon optimizer**; 1M context at 10% of V3.2 KV cache | Two MoEs (V4-Pro 1.6T/49B, V4-Flash 284B/13B); 32T+ tokens; routine 1M-token serving. *Serving layer: DSpark spec-decode drafter (→ 5.4)* |

Read V2 first (MLA), then V3 (which builds on V2's architecture + adds MoE + MTP), then R1 (which
is about *training*, not architecture, and is covered in more depth in module 4.4), then V3.2
(the Dec 2025 attention + RL-scale update), then V4 (the Jun 2026 efficiency + 1M-context update).

---

## DeepSeek-V2 — Multi-head Latent Attention (MLA)

### What it accomplished

- Introduced **MLA**, which cuts the KV cache ~10–20× vs MHA (and ~2–5× vs GQA) at *matched
  quality* — the first attention variant to beat GQA on the quality/cache tradeoff since GQA
  itself.
- Combined MLA with a **fine-grained + shared-expert MoE** (the DeepSeekMoE recipe, 2.5) to ship
  a 236B-total / 21B-active MoE that matched much larger dense models at a fraction of the cost.
- Positioned DeepSeek as a lab that ships genuinely novel architecture, not just engineering.

### How MLA works

**The core idea.** In MHA/GQA you cache full `K` and `V` vectors per token, of total size
`2 · n_kv · d_kv` floats. DeepSeek's observation: the *joint* KV representation is
low-rank — you can compress it into a much smaller latent `c_KV` of dimension `d_c ≪ n_kv·d_kv`,
cache only `c_KV`, and reconstruct `K, V` on the fly.

```
down-project:   c_KV  = W_DKV · x        ∈ ℝ^{d_c}           (cache THIS, tiny)
up-project:     K = W_UK · c_KV,  V = W_UV · c_KV            (reconstruct at compute time)
```

So per-token cache drops from `2·n_kv·d_kv` (e.g. 2048) to `d_c` (e.g. 512) — a 4× cut at
this scale, and the ratio improves as `n_kv·d_kv` grows.

**The absorption trick (why it's fast, not just small).** Naively you'd reconstruct `K, V` from
`c_KV` and then compute attention — but that materializes the things you compressed. The trick:
fold the up-projection matrices into `Q` and the output projection:

```
softmax(Q Kᵀ) V  =  softmax( Q (W_UK c_KV)ᵀ ) (W_UV c_KV)
                 =  softmax( (Q W_UK) c_KVᵀ ) (W_UV c_KV)
                   ^^^^^^^^^^^^                 ^^^^^^^^^^
                   absorb W_UK into Q           absorb W_UV into output proj
```

So at decode time you precompute `Q' = Q·W_UK` once, then attention is computed **directly from
the cached `c_KV`**, without ever materializing `K` or `V`. The KV cache is genuinely just the
latent.

**The RoPE complication (the subtle part).** RoPE (2.3) rotates `Q` and `K` by position-dependent
angles. The absorption trick requires `K = W_UK · c_KV`, but RoPE is applied *after*: the actual
key is `RoPE(W_UK · c_KV)`. Rotation doesn't commute with arbitrary linear maps, so
`RoPE(W_UK · c_KV) ≠ W_UK · RoPE(c_KV)` — you can't absorb `W_UK` into `Q` when RoPE is in the
way.

DeepSeek's solution: **decouple RoPE into a separate, tiny path.** Keep a small per-token
"position key" `k_pe = RoPE(W_KR · x)` that carries the position information outside the
low-rank compression. Cache `(c_KV, k_pe)`. The full key is the concatenation
`K = [W_UK · c_KV ; k_pe]`. The `k_pe` part is small (a few `d_h` floats), so the cache is still
dominated by the compressed `c_KV`. The position info rides along in the uncompressed tail.

This is the kind of detail that looks like a hack but is *load-bearing*: without it, MLA cannot
use RoPE, and RoPE is the universal PE (2.3). The decoupling is what makes MLA + RoPE compose.

### Architecture diff (V2 vs. the Llama/Qwen baseline)

| Component | Llama / Qwen baseline | **DeepSeek-V2** |
|---|---|---|
| Attention | GQA (2.4) | **MLA** (low-rank KV latent + decoupled RoPE) |
| FFN | dense SwiGLU (2.2) | **fine-grained + shared-expert MoE** (2.5) |
| Norm | RMSNorm, pre-LN (2.1) | same |
| PE | RoPE (2.3) | RoPE (decoupled into a separate key path) |
| Load balancing | n/a (dense) | aux loss (V2; replaced in V3) |

---

## DeepSeek-V3 — aux-loss-free MoE + MTP, at 671B

### What it accomplished

- **671B total / 37B active** MoE, trained on 14.8T tokens for **only ~2.788M H800-hours** —
  roughly 1/10 the compute of models in its capability class. This is the headline number: it
  shattered the assumption that frontier models require frontier compute.
- Introduced **auxiliary-loss-free load balancing** for MoE — the bias-based scheme (2.5) that
  replaced the gradient-interfering aux loss and is now the default.
- Added **Multi-Token Prediction (MTP)** — predict multiple future tokens per position during
  training, for richer training signal and a built-in speculative-decoding draft head at inference.
- Matched or beat GPT-4o/Claude-3.5 on many benchmarks; the V3 → R1 → R1-distilled chain made
  DeepSeek the most influential open lab of late 2024 / early 2025.

### How the new pieces work

#### Auxiliary-loss-free load balancing (the MoE fix)

Recall (2.5) the classic MoE balancing is an auxiliary loss `L_aux = N·Σ f_i·P_i` that pushes
expert usage toward uniform. Problems: (a) it's a gradient-interfering hack, (b) the coefficient
needs tuning, (c) at large `N` it can destabilize training.

DeepSeek-V3's replacement: **a per-expert bias added to the router logits**, where the bias is a
*running average of that expert's recent usage* (not a trainable parameter):

```
router_logits_i = (x · W_g)_i  +  b_i
where b_i updates as:  b_i ← b_i + γ · (target_usage - actual_usage_i)
```

If expert `i` is over-used, `b_i` goes negative → fewer tokens pick it. If under-used, `b_i` goes
positive → more tokens pick it. This is a *control loop*, not a loss — there's no gradient
through `b_i`, so it doesn't interfere with the main training objective. Stability improves and
the coefficient-tuning problem disappears. **This is the 2024+ MoE default.**

The through-line from Switch (2021) → DeepSeek-V3 (2024): *make balancing less of a gradient hack
and more of a feedback controller*. Same goal, much cleaner mechanism.

#### Multi-Token Prediction (MTP)

Standard NTP predicts one token ahead per position. MTP predicts `D+1` tokens ahead using `D`
extra shallow "MTP heads" stacked on the shared trunk:

```
depth 0 (trunk):       h_t        →  predict x_{t+1}
depth 1 (MTP head 1):  h_t^{(1)}  =  MTPBlock( h_t,        embed(x_{t+1}) )  →  predict x_{t+2}
depth 2 (MTP head 2):  h_t^{(2)}  =  MTPBlock( h_t^{(1)},  embed(x_{t+2}) )  →  predict x_{t+3}
… up to depth D  (DeepSeek-V3 uses D=1)
```

Each MTP head is a *single* transformer layer + the shared LM head, so it's cheap relative to the
trunk. The heads are **sequential** (depth `d` consumes depth `d-1`'s output and the predicted
token `t+d`), which is the key design choice — it's not `D` independent heads, it's a chain that
forces each depth to condition on the previous prediction.

**Why it helps (training):**
- `D+1`× the supervision signal per trunk forward pass → better data efficiency.
- Forces the trunk's hidden state `h_t` to contain enough information to predict *two* tokens
  ahead, not just one → richer, more planful representations.

**Why it helps (inference):**
- The MTP heads are a *built-in draft model* for speculative decoding — propose `D` tokens, verify
  with the trunk in one pass. Or, as DeepSeek does for standard serving, just drop the MTP heads
  and use the depth-0 head (no inference overhead).
- This dual use (training signal + speculative decoding) is why MTP is more than a training trick.

MTP originates in Gloeckle et al. 2024 ([2404.19737](https://arxiv.org/abs/2404.19737),
Meta); DeepSeek-V3 popularized it at flagship scale, and GLM-4.5 (3.6) adopted it too.

### V3 architecture at a glance

- 61 layers, d_model=7168, 128 attention heads (MLA, d_c=512, decoupled RoPE)
- MoE FFN: 1 shared expert + 256 routed experts (top-8 routed), fine-grained
- 671B total params, **37B active** per token
- MTP depth 1
- Trained on 14.8T tokens (heavily curated, multilingual, code-heavy)

---

## DeepSeek-R1 — reasoning via pure RL (GRPO)

R1 is mostly a *training* story, covered in depth in [module 4.4](../../04-training-and-alignment/04-reasoning/).
The architecture-relevant summary:

- **R1-Zero**: apply **GRPO** (Group Relative Policy Optimization) RL directly to the V3 base
  model, with an accuracy-based reward + format reward, *no supervised fine-tuning on
  human-written chain-of-thought*. Reasoning behavior **emerges** — the model learns to produce
  long `<think>` traces, self-verify, backtrack, etc., without being shown how.
- **R1**: add a small amount of cold-start SFT (seed reasoning data) before RL to fix
  R1-Zero's readability/language-mixing issues, then RL again. This is the released model.
- **R1-Distilled**: take R1's reasoning outputs and SFT them into small dense models
  (Qwen/Llama 1.5B–70B). The distilled models punch far above their size — direct evidence that
  the *reasoning behavior* is transferable via distillation, even if the recipe to *produce* it
  from scratch is the hard part.

**GRPO** (no critic): standard PPO needs a learned value function (critic), which is expensive
and unstable for LLMs. GRPO estimates the baseline from a *group* of sampled responses to the
same prompt (sample `G` completions, normalize advantages by the group's mean/std), eliminating
the critic. This is the key engineering trick that made RL-on-LLM tractable for DeepSeek.

### Architecture relevance

R1 uses the **V3 architecture unchanged** — it's a training recipe, not an architecture change.
But it has architectural *implications* that shape 2025 designs:

- The `<think>…</think>` trace format and the "reasoning tokens" budget became a first-class
  concern; models are now trained/inferenced with explicit reasoning-token budgets.
- The distillation result (small dense models can be strong reasoners if distilled from a strong
  reasoner) reframed the small-model landscape — Qwen/Llama small models got R1-distilled
  variants.

---

## DeepSeek-V3.2 — DeepSeek Sparse Attention (DSA) + scaled RL

> Source: abstract of [2512.02556](https://arxiv.org/abs/2512.02556) (read in full before
> writing). This is DeepSeek's Dec 2025 update and its first attention redesign since MLA.

### What it accomplished (per the abstract)

The abstract states V3.2 "harmonizes high computational efficiency with superior reasoning and
agent performance" and names three "key technical breakthroughs":

1. **DeepSeek Sparse Attention (DSA)** — "an efficient attention mechanism that substantially
   reduces computational complexity while preserving model performance in long-context
   scenarios." This is the headline architectural contribution: a *new* sparse attention from
   DeepSeek, distinct from MLA (V2's low-rank compression). Where MLA compressed the KV cache via
   low-rank projection (3.1 above), DSA reduces *computational complexity* via sparsity —
   complementary axes of the same long-context efficiency goal.
2. **Scalable Reinforcement Learning Framework** — "by implementing a robust reinforcement
   learning protocol and scaling post-training compute, DeepSeek-V3.2 performs comparably to
   GPT-5." The abstract calls out a high-compute variant, **DeepSeek-V3.2-Speciale**, which
   "surpasses GPT-5 and exhibits reasoning proficiency on par with Gemini-3.0-Pro, achieving
   gold-medal performance in both the 2025 International Mathematical Olympiad (IMO) and the
   International Olympiad in Informatics (IOI)." This is the RL-scaling thesis (4.4, R1 above)
   pushed to frontier-comparable reasoning.
3. **Large-Scale Agentic Task Synthesis Pipeline** — "to integrate reasoning into tool-use
   scenarios," a "novel synthesis pipeline that systematically generates training data at scale,"
   yielding "substantial improvements in generalization and instruction-following robustness
   within complex, interactive environments." This is the same agentic-data-synthesis +
   environment-interaction-RL pattern seen in Kimi K2 (3.7) and GLM-4.5 (3.6) — a 2025
   convergence.

### How it works (per the abstract)

The abstract names DSA and describes its *effect* (reduces complexity, preserves long-context
performance) but does **not** give the sparse-pattern definition (e.g. whether it is
sliding-window, block-sparse, learned-sparsity, or a hybrid). This is a deliberate sourcing
boundary: this module reports what the abstract states and does not speculate on the exact
sparsity mechanism. Consult the downloaded PDF for the DSA definition.

What the abstract *does* make clear is the conceptual relationship to MLA:
- **MLA (V2)** attacked the **memory** axis (KV-cache size via low-rank latent).
- **DSA (V3.2)** attacks the **compute** axis (attention FLOPs via sparsity).
- Both preserve quality — and V3.2's "long-context scenarios" emphasis suggests DSA is what lets
  the model serve long context cheaply even as RL-scaled reasoning increases token budgets.

### Where it sits in the curriculum

V3.2 is the next step in DeepSeek's own attention-evolution line:

```
MLA (V2, 2024) ── low-rank KV compression (memory axis)
   │
   └── DSA (V3.2, 2025) ── sparse attention (compute axis)
```

It also confirms two 2025 cross-lab convergences: (a) **scaled RL for reasoning** (R1 → V3.2 →
Kimi K1.5/K2, all frontier-comparable), and (b) **agentic-data-synthesis + environment RL** as
the post-training pattern (V3.2, Kimi K2, GLM-4.5). And DSA joins the broader sparse/linear
attention theme (2.6, 3.4, 3.5, 3.7) as another point on the "make attention cheaper than
O(T²)" design space.

---

## DeepSeek-V4 — hybrid CSA/HCA attention, mHC, Muon, 1M context

> Source: abstract of [2606.19348](https://arxiv.org/abs/2606.19348) (read in full before
> writing). This is DeepSeek's June 2026 "preview" release and its most aggressive
> long-context-efficiency update.

### What it accomplished (per the abstract)

- Two MoE models: **DeepSeek-V4-Pro** (1.6T total / 49B activated) and **DeepSeek-V4-Flash**
  (284B total / 13B activated), "both supporting a context length of one million tokens."
- Pretrained "on more than 32T diverse and high-quality tokens, followed by a comprehensive
  post-training pipeline."
- **DeepSeek-V4-Pro-Max** ("the maximum reasoning effort mode of DeepSeek-V4-Pro") "redefines the
  state-of-the-art for open models, outperforming its predecessors in core tasks."
- The headline efficiency result: "In the one-million-token context setting, DeepSeek-V4-Pro
  requires only **27% of single-token inference FLOPs** and **10% of KV cache** compared with
  DeepSeek-V3.2." This is what makes "routine" 1M-token support feasible ("thereby making
  long-horizon tasks and further test-time scaling more feasible").
- Checkpoints released at `huggingface.co/collections/deepseek-ai/deepseek-v4`.

### How it works (per the abstract)

The abstract names three "key upgrades in architecture and optimization":

1. **Hybrid attention: CSA + HCA.** "A hybrid attention architecture that combines Compressed
   Sparse Attention (CSA) and Heavily Compressed Attention (HCA) to improve long-context
   efficiency." So V4 runs *two* complementary efficient-attention mechanisms in a hybrid —
   continuing DeepSeek's own attention-evolution line:
   ```
   MLA (V2, 2024) ─ memory axis (low-rank KV latent)
     → DSA (V3.2, 2025) ─ compute axis (sparsity)
       → CSA + HCA (V4, 2026) ─ hybrid of two sparse/compressed variants for 1M context
   ```
   *(The abstract names CSA and HCA but does **not** define their exact mechanisms — e.g.
   whether CSA is block-sparse like MiniMax's MSA or structured differently, or what "heavily
   compressed" means relative to MLA's low-rank compression. This module does not speculate;
   consult the PDF for the CSA/HCA definitions.)*

2. **Manifold-Constrained Hyper-Connections (mHC).** These "enhance conventional residual
   connections." This is a modification of the residual stream (1.0) — the spine that pre-LN
   (2.1) keeps clean. "Hyper-Connections" suggests learned, possibly multi-input skip
   connections (a token's output could depend on multiple earlier layers, not just the
   immediately previous one), with a "manifold constraint" presumably regularizing the learned
   mixing. *(Again, the abstract names the technique but not its exact form; see the PDF.)*

3. **Muon optimizer.** "The Muon optimizer for faster convergence and greater training
   stability." This is notable: Muon is the same optimizer family Kimi K2 built on (with its
   QK-clip addition → MuonClip, 3.7). V4 adopts Muon directly. Two independent labs (DeepSeek,
   Moonshot) now using Muon-variant optimizers at flagship scale is strong evidence Muon is
   displacing AdamW for frontier training in 2026.

### Where it sits in the curriculum

V4 is the culmination of DeepSeek's attention-efficiency line (MLA → DSA → CSA/HCA) and confirms
two cross-lab 2026 convergences:
- **Muon optimizer adoption** (DeepSeek V4 + Kimi K2's MuonClip) — optimizer-level innovation is
  a real 2026 trend, not just Moonshot's one-off.
- **Hybrid sparse/compressed attention for 1M context** — V4's CSA+HCA, MiniMax-M3's MSA
  (below), and Kimi Linear's KDA+MLA (3.7) are all variants of "combine two cheap-attention
  mechanisms to serve million-token context." Three labs, same goal, different mechanisms.

The 10%-of-V3.2 KV-cache number is the most striking concrete result: it means V4 made a further
~10× cut on top of V3.2's already-compressed cache — the long-context efficiency story is not
saturating.

> **Serving cross-reference.** The V4 serving system ships **DSpark** — DeepSeek's
> production speculative-decoding drafter (Cheng et al., 2026) — which supersedes the MTP-1
> serving baseline and accelerates per-user generation 60–85% (V4-Flash) / 57–78% (V4-Pro) under
> live traffic. DSpark is a *serving-system* contribution (a drafter), not a V4 base-architecture
> change; the `DeepSeek-V4-Flash-DSpark` / `DeepSeek-V4-Pro-DSpark` checkpoints are DSpark drafters
> co-deployed *with* the V4 base models. It is covered in [module 5.4 (Speculative Decoding)](../../05-inference-and-serving/04-speculative-decoding/).

---

## DeepSeek-Prover-V2 — RL for formal theorem proving (sidebar)

> Source: abstract presence (verified via arXiv API, [2504.21801](https://arxiv.org/abs/2504.21801)).
> Included as a specialized application of DeepSeek's RL recipe.

Prover-V2 applies the R1-style RL approach (reinforcement learning for subgoal decomposition) to
*formal mathematical reasoning* (theorem proving in Lean). It's a domain-specific demonstration
that the minimalist-RL recipe (4.4) generalizes beyond chat reasoning into verifiable formal
domains. Not a flagship architecture; included for completeness of the DeepSeek lineage and as
a bridge to the formal-reasoning subfield.

---

## Why DeepSeek mattered / legacy

- **MLA is the 2024 attention innovation.** It's the first thing since GQA (2.4) to materially
  move the quality/cache Pareto, and the decoupled-RoPE trick is the canonical solution to
  "low-rank compression + rotary PE don't naively compose." Expect 2025+ long-context models to
  adopt MLA or MLA-variants.
- **The V3 recipe is the open flagship template.** MLA + shared/fine-grained MoE + aux-loss-free
  balancing + MTP, trained at ~1/10 the expected compute. GLM-4.5 (3.6) explicitly follows this
  template; Qwen2.5-MoE and Llama-4 are adjacent.
- **R1 reset the reasoning field.** "Pure RL → emergent reasoning, then distill" is now the
  default reasoning-training story, displacing the "collect huge human CoT corpus + SFT"
  approach. Every lab's 2025 reasoning model is an R1-lineage work.

## Reproduction / verification notes

- MLA's cache-reduction is verifiable by construction (it's a dimensionality argument). The
  quality-matches-MHA claim reproduces in published ablations.
- V3's training-cost figure (~2.788M H800-hours) is *self-reported* and remarkable; treat it as
  credible-but-unverified-by-third-parties. The capability is verifiable through the open weights.
- R1-Zero's "reasoning emerges from pure RL" reproduces in spirit in open re-implementations,
  though the exact emergent behaviors are sensitive to reward design and base model. The
  distilled models' capabilities are directly verifiable (open weights).

## Figures

- [`deepseek-mla.svg`](../../assets/svg/deepseek-mla.svg) — MHA/GQA vs MLA: the down-projection,
  the cache, the absorption trick, the decoupled-RoPE solution.
- [`deepseek-mtp.svg`](../../assets/svg/deepseek-mtp.svg) — NTP vs MTP: the depth-stacked heads
  and the dual training/inference use.

## Related in this repo

- Prerequisites: [GQA/MQA (2.4)](../../02-architecture-innovations/03-attention-efficiency/),
  [MoE (2.5)](../../02-architecture-innovations/05-mixture-of-experts/), [RoPE (2.3)](../../02-architecture-innovations/01-positional-encoding/).
- R1's training story in depth: [Reasoning (4.4)](../../04-training-and-alignment/04-reasoning/).
- The template adopted by GLM: [GLM-4.5 (3.6)](../06-glm/).
