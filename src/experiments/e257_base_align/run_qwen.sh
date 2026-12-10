#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
E=src/experiments/e257_base_align; PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python; export PYTHONPATH=src:.
$E/serve2.sh /data/fxy/models/qwen3-8b Qwen3-8B /data/fxy/models/qwen3-4b Qwen3-4B
r() { $PY -m mtsql --config $E/$1.yaml > $E/run_$1.log 2>&1; echo "完成 $1 $(date +%m-%d_%H:%M) rc=$?"; }
(r q8b_rbase_s0) & (r q4b_rbase_s0) & wait
echo "=== 全部完成"
