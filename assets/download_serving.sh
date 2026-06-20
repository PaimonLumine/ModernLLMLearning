#!/usr/bin/env bash
set -u
ROOT="E:/CodeSpace/ModernLLMLearning"
MASTER="$ROOT/assets/papers"
mkdir -p "$MASTER"
PAPERS=(
  "2309.06180  05-inference-and-serving/01-vllm-pagedattention   kwon2023-efficient-memory-management-for-llm-serving-with-pagedattention-vllm.pdf"
  "2312.07104  05-inference-and-serving/02-sglang-radixattention zheng2023-sglang-efficient-execution-of-structured-language-model-programs.pdf"
  "2308.16369  05-inference-and-serving/03-scheduling-chunked-prefill agrawal2023-sarathi-efficient-llm-inference-by-piggybacking-decodes-with-chunked-prefills.pdf"
  "2401.09670  05-inference-and-serving/03-scheduling-chunked-prefill zhong2024-distserve-disaggregating-prefill-and-decoding-for-goodput-optimized-llm-serving.pdf"
  "2401.10774  05-inference-and-serving/04-speculative-decoding  cai2024-medusa-simple-llm-inference-acceleration-framework-with-multiple-decoding-heads.pdf"
  "2401.15077  05-inference-and-serving/04-speculative-decoding  li2024-eagle-speculative-sampling-requires-rethinking-feature-uncertainty.pdf"
  "2501.01005  05-inference-and-serving/05-attention-kernels    ye2025-flashinfer-efficient-and-customizable-attention-engine-for-llm-inference-serving.pdf"
)
ok=0; fail=0
for entry in "${PAPERS[@]}"; do
  read -r id subdir fname <<< "$entry"
  dest_dir="$ROOT/$subdir/papers"; mkdir -p "$dest_dir"
  module_path="$dest_dir/$fname"; master_path="$MASTER/$fname"
  if [[ -s "$master_path" ]]; then cp -n "$master_path" "$module_path" 2>/dev/null; ok=$((ok+1)); echo "SKIP(cached) $id"; continue; fi
  if curl -sL --fail --max-time 120 -o "$master_path" "https://arxiv.org/pdf/${id}"; then
    if head -c 4 "$master_path" | grep -q "%PDF"; then cp "$master_path" "$module_path"; ok=$((ok+1)); echo "OK   $id -> $subdir"
    else rm -f "$master_path"; fail=$((fail+1)); echo "BAD  $id (not PDF)"; fi
  else rm -f "$master_path"; fail=$((fail+1)); echo "FAIL $id -> $subdir"; fi
done
echo "--- downloaded ok=$ok fail=$fail"
