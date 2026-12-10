#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
E=src/experiments/e248_ops_check
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python
r() { PYTHONPATH=src:. $PY -m mtsql --config $E/$1.yaml > $E/run_$1.log 2>&1; echo "完成 $1 $(date +%m-%d_%H:%M)"; }
(r train_O7) & (r train_OC) & wait
echo "=== 全部完成 $(date +%m-%d_%H:%M)"
