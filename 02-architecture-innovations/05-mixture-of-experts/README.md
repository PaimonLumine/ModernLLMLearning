# Mixture of Experts — Sparse MoE, GShard, Switch Transformer

> **Module 2.5 ⭐** · The mechanism that lets you scale *parameters* (capacity) without scaling
> *FLOPs* (compute per token). Every 2024+ flagship — DeepSeek-V3, Qwen2.5-MoE, GLM-4.5,
  Llama-4, Mixtral — is an MoE.

**Papers (local in `./papers/`):**
- Shazeer, Mirhoseini, Dutkiewicz, Le, Davis, Chen, … — *Outrageously Large Neural Networks:
  The Sparsely-Gated Mixture-of-Experts Layer*, ICLR 2017. ArXiv
  [1701.06538](https://arxiv.org/abs/1701.06538)  *(Sparse MoE, original)*
- Lepikhin, Lee, Xu, Chen, Schuster, Qi, … — *GShard: Scaling Giant Models with Conditional
  Computation and Automatic Sharding*, 2020. ArXiv [2006.16668](https://arxiv.org/abs/2006.16668)
- Fedus, Zoph, Shazeer — *Switch Transformers: Scaling to Trillion Parameter Models with Simple
  and Efficient Sparsity*, JMLR 2022. ArXiv [2101.03961](https://arxiv.org/abs/2101.03961)

![diagram](../../assets/svg/mixture-of-experts.svg)

---

## TL;DR

A dense FFN applies the *same* matmuls to every token. A **Mixture-of-Experts (MoE)** layer
replaces that single FFN with `N` parallel FFNs ("experts") and a **router** that sends each
token to only the top-`k` of them (typically `k=1` or `2`). The model now has `N×` the parameters
but only ~`k/N×` the FLOPs per token — you get more capacity per unit of compute, at the cost of
memory (all experts must be resident) and the engineering of routing + load balancing. Switch
Transformer (2021) proved this scales to a trillion parameters; DeepSeekMoE (2024) added the
**shared expert** idea (one always-on expert for common knowledge, routed experts specialize),
which is the modern recipe.

## The problem before

Scaling laws (4.1) say: more parameters + more data = better models, *but* the cost of a dense
model scales with its parameter count — a 1T-parameter dense model does 1T-parameter-worth of
FLOPs per token, which is unaffordable. The question: can you get the *capacity* of a 1T-parameter
model at the *compute* of a 100B-parameter one?

**Conditional computation** is the answer: have many parameters, but only *use* a few per token.
This had been proposed (Jacobs 1991, Bengio 2013) but never made to work well at scale. Shazeer
2017 was the first clean, scalable formulation.

## What it accomplished (each paper)

### Sparse MoE (Shazeer 2017)
- Defined the modern MoE layer: `N` experts, a router producing a softmax over experts, top-`k`
  gating, **noisy** top-k for exploration.
- Introduced the **load-balancing loss** — an auxiliary term that penalizes uneven expert usage,
  without which training collapses (a few experts get all the traffic, the rest atrophy).
- Scaled LSTMs to 137B parameters (huge at the time) with 6× training speedup vs dense.

### GShard (2020)
- Brought MoE to Transformers and, crucially, to **distributed training**: showed how to shard
  experts across devices (one expert per core, tokens all-to-all'd to their assigned expert) so
  the model fits on a TPU pod.
- Established the recipe for trillion-scale *translation* models. The "GShard" topology
  (expert-parallel sharding) is still how every MoE is trained today.

### Switch Transformer (2021)
- Simplified to **top-1 routing** (each token goes to exactly one expert). Counterintuitively,
  this is *better* than top-2: simpler routing, less communication, and the saved FLOPs can go
  into more experts.
- Scaled to 1T parameters, 4× faster pretraining than the T5 dense baseline at equal FLOPs.
- Made MoE *practical* for general language modeling, not just translation. Everything since is a
  refinement.

## How it works

### The MoE layer (replacing the FFN)

Given input `x ∈ ℝ^{T×d_model}` (the residual stream after the attention sublayer):

```
router logits:  g = x · W_g        ∈ ℝ^{T×N}      (W_g ∈ ℝ^{d_model×N})
router probs:   p = softmax(g)     ∈ ℝ^{T×N}
select top-k:   for each token t, pick the k experts with highest p_t
output:         y_t = Σ_{i ∈ top-k(t)}  p_t,i · FFN_i(x_t)
```

So each token is processed by `k` of the `N` experts, weighted by their router probability. The
attention sublayer is **unchanged** — only the FFN is replaced.

**Parameters vs FLOPs.** With `N` experts each of width `d_ff`, the layer has `N ×` the FFN
parameters, but each token only invokes `k` of them, so per-token FLOPs are `k/N ×` the dense
equivalent. A typical config: `N=8, k=2` → 8× parameters, 1× FLOPs (roughly — plus the always-on
shared expert, see below).

### Load balancing (the hard part)

The router is differentiable via softmax, but if expert 3 gets slightly more traffic early in
training, it learns faster → gets even more traffic → a feedback loop leaves the other experts
undertrained ("expert collapse"). Two fixes:

1. **Auxiliary loss** (Shazeer 2017, Switch, GShard). Add a term that minimizes the variance of
   per-expert traffic:
   ```
   L_aux = N · Σ_i  f_i · P_i
   ```
   where `f_i` = fraction of tokens routed to expert `i`, `P_i` = average router prob for expert
   `i`. This pushes toward uniform usage. Weighted by a small coefficient (e.g. 0.01). It works,
   but it's a gradient-interfering hack and the coefficient needs tuning.

2. **Auxiliary-loss-free balancing** (DeepSeek-V3, 3.1). Don't add a loss. Instead, **bias each
   expert's router score** by a term proportional to its recent average usage: experts that have
   been used a lot get a negative bias (so fewer tokens pick them), under-used experts get a
   positive bias. The bias is a running statistic, not a gradient-trainable parameter. This
   achieves balance *without* any loss-term gradient interference. It is the 2024+ default.

### The shared-expert idea (DeepSeekMoE 2024)

A subtle problem with vanilla MoE: the router will route similar tokens to the same expert, but
*all* tokens need some "common" processing (basic syntax, frequent-word knowledge). With pure
routing, this common knowledge gets duplicated across experts (wasting capacity) or unevenly
distributed.

**DeepSeekMoE's fix**: keep one (or a few) experts **always on** — the "shared expert" — and
route only the *specialized* computation:

```
y_t = SharedFFN(x_t)  +  Σ_{i ∈ top-k(t)}  p_t,i · RoutedFFN_i(x_t)
```

The shared expert handles common patterns; routed experts genuinely specialize. Empirically this
gives better quality per active FLOP and is the recipe in DeepSeek-V2/V3, Qwen2.5-MoE, GLM-4.5,
and others.

### Fine-grained experts (the other DeepSeekMoE idea)

Instead of `N=8` fat experts, use `N=64` small ones (each `1/8` the size) and route to `k=8` of
them. Same total params and active params, but more combinations → finer-grained specialization.
Often combined with shared experts.

## Architecture diff

| Design | Experts | Per-token active | Load balancing | Quality per FLOP | Used in |
|---|---|---|---|---|---|
| Dense FFN | 1 | 1 | n/a | 1.0× (baseline) | small models, dense Llama/Qwen |
| Sparse MoE (Shazeer / Switch) | N (e.g. 64) | top-1 or top-2 | aux loss | ~2–4× better | Switch, GShard, Mixtral |
| **Shared + fine-grained MoE** | shared + N small routed | shared + top-k | **aux-loss-free (DeepSeek)** | **best** | **DeepSeek-V2/V3, Qwen2.5-MoE, GLM-4.5** |

## Why it mattered / legacy

- **MoE is how flagships hit 100B–1T+ parameters at affordable training/serve cost.** DeepSeek-V3
  is 671B total / 37B active; Qwen2.5-MoE is similar; GLM-4.5 is in this regime. Without MoE, a
  671B dense model would be uneconomic to train or serve.
- **The "conditional computation" thesis is now mainstream.** It's not just for FFNs — the
  same idea (route to a subset of parameters) appears in long-context attention (sliding-window +
  global experts in MiniMax-01, 3.5), in MoE *vision* models, and in routing for reasoning
  ("which skill to invoke").
- **DeepSeek's two refinements** — shared experts and aux-loss-free balancing — are the most
  copied MoE ideas of 2024. They made MoE *reliable* enough to ship in open flagships. The
  through-line from Switch (2021) to DeepSeek-V3 (2024) is "make the routing both smarter
  (shared expert) and more stable (no aux loss)."

## Reproduction / verification notes

- Switch Transformer's speedup-vs-dense-at-equal-FLOPs reproduces in open re-implementations.
- DeepSeekMoE's shared-expert improvement reproduces in small-scale ablations; the aux-loss-free
  balancing's stability advantage is harder to verify without large-scale training, but the
  published recipes (and the fact that everyone adopted them) are strong evidence.
- A persistent caveat: MoE models are **harder to serve** than dense ones (all experts must be
  in memory; expert-parallelism adds communication). Some 2024 "we serve it dense" narratives
  (e.g. reports that Mixtral was distilled to dense for some deployments) are real trade-offs,
  not defeats of the MoE idea.

## Figures

- [`mixture-of-experts.svg`](../../assets/svg/mixture-of-experts.svg) — dense FFN vs sparse MoE
  vs shared-expert MoE, plus the two load-balancing approaches.

## Related in this repo

- The FFN being replaced: [Transformer anatomy (1.0)](../../01-foundations/02-transformer-anatomy/),
  [SwiGLU (2.2)](../04-activation-functions/).
- MoE in flagship context: [DeepSeek V2/V3 (3.1)](../../03-lab-architectures/02-deepseek/),
  [Qwen (3.3)](../../03-lab-architectures/04-qwen/), [GLM-4.5 (3.6)](../../03-lab-architectures/06-glm/).
