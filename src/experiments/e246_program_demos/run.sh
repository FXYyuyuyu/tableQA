#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
E=src/experiments/e246_program_demos
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python
r() { PYTHONPATH=src:. $PY -m mtsql --config $E/$1.yaml > $E/run_$1.log 2>&1; echo "完成 $1 $(date +%H:%M)"; }
(r dev_prog) & (r train_prog) & wait
echo "=== 全部完成"
