#!/usr/bin/env bash
set -u
ROOT="E:/CodeSpace/ModernLLMLearning"
MASTER="$ROOT/assets/papers"
mkdir -p "$MASTER"
PAPERS=(
  "2501.12599  03-lab-architectures/07-moonshot          kimi-team2025-kimi-k1.5-scaling-reinforcement-learning-with-llms.pdf"
  "2507.20534  03-lab-architectures/07-moonshot          kimi-team2025-kimi-k2-open-agentic-intelligence.pdf"
  "2510.26692  03-lab-architectures/07-moonshot          kimi-team2025-kimi-linear-an-expressive-efficient-attention-architecture.pdf"
  "2602.02276  03-lab-architectures/07-moonshot          kimi-team2026-kimi-k2.5-visual-agentic-intelligence.pdf"
  "2512.02556  03-lab-architectures/02-deepseek          deepseek-ai2025-deepseek-v3.2-pushing-the-frontier-of-open-llms.pdf"
  "2504.21801  03-lab-architectures/02-deepseek          ren2025-deepseek-prover-v2-advancing-formal-mathematical-reasoning.pdf"
  "2505.09388  03-lab-architectures/04-qwen             yang2025-qwen3-technical-report.pdf"
  "2508.06471  03-lab-architectures/06-glm              glm-4.5-team2025-glm-4.5-agentic-reasoning-and-coding-foundation-models.pdf"
  "2602.15763  03-lab-architectures/06-glm              glm-5-team2026-glm-5-from-vibe-coding-to-agentic-engineering.pdf"
  "2609.19969  03-lab-architectures/02-deepseek          deepseek-ai2026-deepseek-v4.1-flash-pushing-the-limits-of-kv-cache-compression.pdf"
  "2607.24653  03-lab-architectures/07-moonshot          kimi-team2026-kimi-k3-open-frontier-intelligence.pdf"
)
# NOTE: MiniMax-M4 (2026) is a technical-report PDF with no arXiv ID. Mirror
# assets/papers/minimax2026-minimax-m4-scaling-intelligence-under-compute-constraints.pdf
# into 03-lab-architectures/05-minimax/papers/ manually; Qwen4-35B-A3B has no paper (model card only).
ok=0; fail=0
for entry in "${PAPERS[@]}"; do
  read -r id subdir fname <<< "$entry"
  dest_dir="$ROOT/$subdir/papers"; mkdir -p "$dest_dir"
  module_path="$dest_dir/$fname"; master_path="$MASTER/$fname"
  if [[ -s "$master_path" ]]; then cp -n "$master_path" "$module_path" 2>/dev/null; ok=$((ok+1)); continue; fi
  if curl -sL --fail --max-time 120 -o "$master_path" "https://arxiv.org/pdf/${id}"; then
    if head -c 4 "$master_path" | grep -q "%PDF"; then cp "$master_path" "$module_path"; ok=$((ok+1)); echo "OK   $id -> $subdir"
    else rm -f "$master_path"; fail=$((fail+1)); echo "BAD  $id (not PDF)"; fi
  else rm -f "$master_path"; fail=$((fail+1)); echo "FAIL $id -> $subdir"; fi
done
echo "--- downloaded ok=$ok fail=$fail"
