#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
E=src/experiments/e224_follow_context
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python
r() { PYTHONPATH=src:. $PY -m mtsql --config $E/$1.yaml > $E/run_$1.log 2>&1; echo "完成 $1 $(date +%H:%M)"; }
(r train_P) & (r train_B1) & (r train_H) & (r dev_e170fix) & (r dev_P) & (r dev_B1) & (r dev_H) & (r dev_compeditfix) & wait
echo "=== 全部完成 $(date +%H:%M)"
