#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
E=src/experiments/e256_scale; B=src/experiments/e257_base_align; PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python; export PYTHONPATH=src:.
$E/serve_tp2.sh /data/fxy/models/qwen3-14b Qwen3-14B || exit 1
$PY -m mtsql --config $B/q14b_rbase_s0.yaml > $B/run_q14b_rbase_s0.log 2>&1; echo "完成 14B Rose 基线 $(date +%m-%d_%H:%M)"
SINGLE_PORT=8017 SKIP_BARE=1 $E/deploy.sh q14b Qwen3-14B
echo "=== 全部完成 $(date +%m-%d_%H:%M)"
