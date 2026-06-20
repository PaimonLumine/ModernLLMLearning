#!/usr/bin/env bash
# Downloads all papers cited in the curriculum into each module's papers/ folder
# AND a master mirror in assets/papers/. Idempotent: skips files that already exist.
set -u
ROOT="E:/CodeSpace/ModernLLMLearning"
MASTER="$ROOT/assets/papers"

# format: "arxiv_id  dest_subdir  filename"
PAPERS=(
  "1706.03762  01-foundations/01-attention-is-all-you-need  vaswani2017-attention-is-all-you-need.pdf"
  "1810.04805  01-foundations/03-bert                       devlin2018-bert.pdf"
  "1801.1017   01-foundations/04-gpt-family                 radford2018-gpt1-improving-language-understanding-by-generative-pretraining.pdf"
  "2005.14165  01-foundations/04-gpt-family                 brown2020-gpt3-language-models-are-few-shot-learners.pdf"
  "1910.10683  01-foundations/05-t5                         raffel2019-t5-exploring-the-limits-of-transfer-learning.pdf"
  "1607.06450  02-architecture-innovations/02-normalization ba2016-layer-normalization.pdf"
  "1910.07467  02-architecture-innovations/02-normalization zhang2019-root-mean-square-layer-normalization.pdf"
  "2002.04745  02-architecture-innovations/02-normalization xiong2020-on-layer-normalization-in-the-transformer-architecture.pdf"
  "2203.00555  02-architecture-innovations/02-normalization wang2022-deepnorm.pdf"
  "2002.05202  02-architecture-innovations/04-activation-functions shazeer2020-glu-variants-improve-transformer.pdf"
  "2104.09864  02-architecture-innovations/01-positional-encoding su2021-roformer-enhanced-transformer-with-rotary-position-embedding.pdf"
  "2108.12409  02-architecture-innovations/01-positional-encoding press2021-train-short-test-long-attention-with-linear-biases.pdf"
  "2205.14135  02-architecture-innovations/03-attention-efficiency dao2022-flashattention-fast-and-memory-efficient-exact-attention.pdf"
  "2307.08691  02-architecture-innovations/03-attention-efficiency dao2023-flashattention-2-faster-attention-with-better-parallelism-and-work-partitioning.pdf"
  "1911.02150  02-architecture-innovations/03-attention-efficiency shazeer2019-fast-transformer-decoding-with-one-write-head.pdf"
  "2305.13245  02-architecture-innovations/03-attention-efficiency ainslie2023-gqa-training-generalized-multi-query-transformer-models-from-multi-head-checkpoints.pdf"
  "1701.06538  02-architecture-innovations/05-mixture-of-experts shazeer2017-outrageously-large-neural-networks-the-sparsely-gated-mixture-of-experts-layer.pdf"
  "2006.16668  02-architecture-innovations/05-mixture-of-experts lepikhin2020-gshard-scaling-giant-models-with-conditional-computation.pdf"
  "2101.03961  02-architecture-innovations/05-mixture-of-experts fedus2021-switch-transformers-scaling-to-trillion-parameter-models.pdf"
  "2312.00752  02-architecture-innovations/06-alternative-architectures gu2023-mamba-linear-time-sequence-modeling-with-selective-state-spaces.pdf"
  "2204.02311  03-lab-architectures/01-google               chowdhery2022-palm-scaling-language-modeling-with-pathways.pdf"
  "2203.15556  03-lab-architectures/01-google               hoffmann2022-training-compute-optimal-large-language-models-chinchilla.pdf"
  "2312.11805  03-lab-architectures/01-google               gemini-team2023-gemini-a-family-of-highly-capable-multimodal-models.pdf"
  "2405.04434  03-lab-architectures/02-deepseek             deepseek-ai2024-deepseek-v2-a-strong-economical-and-efficient-mixture-of-experts-language-model.pdf"
  "2412.19437  03-lab-architectures/02-deepseek             deepseek-ai2024-deepseek-v3-technical-report.pdf"
  "2501.12948  03-lab-architectures/02-deepseek             deepseek-ai2025-deepseek-r1-incentivizing-reasoning-capability.pdf"
  "2309.16609  03-lab-architectures/04-qwen                bai2023-qwen-technical-report.pdf"
  "2407.10671  03-lab-architectures/04-qwen                yang2024-qwen2-technical-report.pdf"
  "2406.11704  03-lab-architectures/03-nvidia              nvidia2024-nemotron-4-340b-technical-report.pdf"
  "2504.03624  03-lab-architectures/03-nvidia              nvidia2025-nemotron-h-hybrid-mamba-transformer-models.pdf"
  "2505.00949  03-lab-architectures/03-nvidia              nvidia2025-llama-nemotron-efficient-reasoning-models.pdf"
  "2405.17428  03-lab-architectures/03-nvidia              lee2024-nv-embed-improved-techniques-for-training-llms-as-generalist-embedding-models.pdf"
  "2501.08313  03-lab-architectures/05-minimax             minimax2025-minimax-01-scaling-foundation-models-with-lightning-attention.pdf"
  "2406.12793  03-lab-architectures/06-glm                glm-team2024-glm-4-a-capable-multilingual-multimodal-model.pdf"
  "2001.08361  04-training-and-alignment/01-scaling-laws  kaplan2020-scaling-laws-for-neural-language-models.pdf"
  "2203.02155  04-training-and-alignment/03-alignment     ouyang2022-training-language-models-to-follow-instructions-with-human-feedback-instructgpt.pdf"
  "2212.08073  04-training-and-alignment/03-alignment     bai2022-constitutional-ai-harmlessness-from-ai-feedback.pdf"
  "2305.18290  04-training-and-alignment/03-alignment     rafailov2023-direct-preference-optimization-dpo.pdf"
  "2201.11903  04-training-and-alignment/04-reasoning     wei2022-chain-of-thought-prompting-elicits-reasoning.pdf"
)

mkdir -p "$MASTER"
ok=0; fail=0
for entry in "${PAPERS[@]}"; do
  read -r id subdir fname <<< "$entry"
  dest_dir="$ROOT/$subdir/papers"
  mkdir -p "$dest_dir"
  module_path="$dest_dir/$fname"
  master_path="$MASTER/$fname"
  if [[ -s "$master_path" ]]; then
    cp -n "$master_path" "$module_path" 2>/dev/null
    ok=$((ok+1)); continue
  fi
  url="https://arxiv.org/pdf/${id}"
  # try arxiv pdf endpoint
  if curl -sL --fail --max-time 90 -o "$master_path" "$url"; then
    # sanity: ensure it is a PDF (starts with %PDF)
    if head -c 4 "$master_path" | grep -q "%PDF"; then
      cp "$master_path" "$module_path"
      ok=$((ok+1))
      echo "OK   $id -> $subdir"
    else
      rm -f "$master_path"; fail=$((fail+1)); echo "BAD  $id (not a PDF)"
    fi
  else
    rm -f "$master_path"; fail=$((fail+1)); echo "FAIL $id -> $subdir"
  fi
done
echo "---"
echo "downloaded ok=$ok fail=$fail"
