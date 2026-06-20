#!/usr/bin/env bash
set -u
ROOT="E:/CodeSpace/ModernLLMLearning"
MASTER="$ROOT/assets/papers"
mkdir -p "$MASTER"
PAPERS=(
  "2606.19348  03-lab-architectures/02-deepseek  deepseek-ai2026-deepseek-v4-towards-highly-efficient-million-token-context-intelligence.pdf"
  "2606.13392  03-lab-architectures/05-minimax  minimax2026-minimax-sparse-attention.pdf"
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
