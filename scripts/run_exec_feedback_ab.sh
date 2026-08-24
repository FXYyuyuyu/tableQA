#!/usr/bin/env bash
# [NEW] A/B: does EXECUTION-GROUNDED feedback lift self-verify recall above the ~16% ceiling?
# Re-runs the SAME 150+150 split WITH --exec_feedback for both judge models, then prints a
# 4-column comparison against the existing no-feedback results.
#
# Usage:
#   bash scripts/run_exec_feedback_ab.sh <DEEPSEEK_KEY> <QWEN_DASHSCOPE_KEY> [PROXY] [N]
set -e

KEY_DEEPSEEK="$1"; KEY_QWEN="$2"; PROXY="${3:-}"; N="${4:-150}"
PY="/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python -u"
LOG_DIR='log/sparc/deepseek-v4-pro__seed_42__eot_pf__content_3__db_4__shot_per_db_4__coe'
DS_MODEL='deepseek-v4-pro'; DS_URL='https://api.deepseek.com'
QW_MODEL='qwen3.7-max';     QW_URL='https://dashscope.aliyuncs.com/compatible-mode/v1'

if [ -z "$KEY_DEEPSEEK" ] || [ -z "$KEY_QWEN" ]; then
  echo "usage: $0 <DEEPSEEK_KEY> <QWEN_DASHSCOPE_KEY> [PROXY] [N]"; exit 1
fi
if [ -n "$PROXY" ]; then export https_proxy="$PROXY" http_proxy="$PROXY" all_proxy="$PROXY"; fi

echo "===== $DS_MODEL + exec_feedback (n=$N) ====="
$PY scripts/self_verify_experiment.py --model "$DS_MODEL" --api_key "$KEY_DEEPSEEK" \
    --base_url "$DS_URL" --n "$N" --seed 42 --exec_feedback --resume

echo "===== $QW_MODEL + exec_feedback (n=$N) ====="
$PY scripts/self_verify_experiment.py --model "$QW_MODEL" --api_key "$KEY_QWEN" \
    --base_url "$QW_URL" --n "$N" --seed 42 --exec_feedback --resume

echo ""
echo "===== 4-WAY COMPARISON (baseline vs +exec_feedback) ====="
$PY scripts/compare_self_verify.py --files \
    "$LOG_DIR/self_verify_results__${DS_MODEL}.json" \
    "$LOG_DIR/self_verify_results__${DS_MODEL}__exec.json" \
    "$LOG_DIR/self_verify_results__${QW_MODEL}.json" \
    "$LOG_DIR/self_verify_results__${QW_MODEL}__exec.json"
