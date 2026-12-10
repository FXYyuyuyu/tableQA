#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
E=src/experiments/e221_follow_lesson
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python
r() { PYTHONPATH=src:. $PY -m mtsql --config $E/$1.yaml > $E/run_$1.log 2>&1; echo "完成 $1 $(date +%H:%M)"; }
(r train_F0b) & (r train_F1) & (r train_F2) & (r dev_F0b) & (r dev_F1) & (r dev_F2) & wait
echo "=== 全部完成 $(date +%H:%M)"
