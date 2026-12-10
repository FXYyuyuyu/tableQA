#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
E=src/experiments/e257_base_align; PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python; export PYTHONPATH=src:.
r() { timeout 5400 $PY -m mtsql --config $E/$1.yaml > $E/run_$1.log 2>&1; echo "完成 $1 $(date +%m-%d_%H:%M) rc=$?"; }
(r oss_rbase_s0) & (r oss_rbase_s1) & wait
echo "=== 全部完成"
