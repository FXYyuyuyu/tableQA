#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
E=src/experiments/e249_how_oracle
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python
r() { PYTHONPATH=src:. $PY -m mtsql --config $E/$1.yaml > $E/run_$1.log 2>&1; echo "完成 $1 $(date +%m-%d_%H:%M)"; }
(r train_OS) & (r train_OL) & wait
echo "=== 全部完成 $(date +%m-%d_%H:%M)"
