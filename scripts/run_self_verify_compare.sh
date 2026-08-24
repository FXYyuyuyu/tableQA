#!/usr/bin/env bash
# [NEW] One-shot driver: run the self-verify experiment with two judge models from
# DIFFERENT model series, then print the side-by-side comparison.
#   judge 1: deepseek-v4-pro  (same model that generated the SQL -> self-check)
#   judge 2: qwen3.7-max      (different series / stronger external judge)
#
# Each model uses its OWN api key + base_url (DeepSeek vs DashScope OpenAI-compatible).
#
# Usage:
#   bash scripts/run_self_verify_compare.sh <DEEPSEEK_KEY> <QWEN_DASHSCOPE_KEY> [PROXY] [N]
# Example:
#   bash scripts/run_self_verify_compare.sh sk-deep xxx-qwen "" 150
set -e

KEY_DEEPSEEK="$1"
KEY_QWEN="$2"
PROXY="${3:-}"
N="${4:-150}"
PY="/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python -u"   # -u = unbuffered, so errors show live
LOG_DIR='log/sparc/deepseek-v4-pro__seed_42__eot_pf__content_3__db_4__shot_per_db_4__coe'

# --- model registry: name | base_url | key  (edit model ids/urls here if needed) ---
DS_MODEL='deepseek-v4-pro'
DS_URL='https://api.deepseek.com'
QW_MODEL='qwen3.7-max'
QW_URL='https://dashscope.aliyuncs.com/compatible-mode/v1'   # DashScope OpenAI-compatible

if [ -z "$KEY_DEEPSEEK" ] || [ -z "$KEY_QWEN" ]; then
  echo "usage: $0 <DEEPSEEK_KEY> <QWEN_DASHSCOPE_KEY> [PROXY] [N]"; exit 1
fi
if [ -n "$PROXY" ]; then
  export https_proxy="$PROXY" http_proxy="$PROXY" all_proxy="$PROXY"
fi

echo "==================== JUDGE 1: $DS_MODEL (self-check, n=$N) ===================="
$PY scripts/self_verify_experiment.py \
    --model "$DS_MODEL" --api_key "$KEY_DEEPSEEK" --base_url "$DS_URL" \
    --n "$N" --seed 42 --resume

echo "==================== JUDGE 2: $QW_MODEL (cross-series, n=$N) ===================="
$PY scripts/self_verify_experiment.py \
    --model "$QW_MODEL" --api_key "$KEY_QWEN" --base_url "$QW_URL" \
    --n "$N" --seed 42 --resume

echo ""
echo "==================== SIDE-BY-SIDE COMPARISON ===================="
$PY scripts/compare_self_verify.py --files \
    "$LOG_DIR/self_verify_results__${DS_MODEL}.json" \
    "$LOG_DIR/self_verify_results__${QW_MODEL}.json"
