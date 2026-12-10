#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
E=src/experiments/e229_first_reflect
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python
PYTHONPATH=src:. $PY src/experiments/e225_follow_form/check_engine.py > $E/check_engine3.log 2>&1 || { echo "引擎不一致,停止"; exit 1; }
r() { PYTHONPATH=src:. $PY -m mtsql --config $E/$1.yaml >> $E/run_$1.log 2>&1; echo "完成 $1 $(date +%H:%M)"; }
(r train_F) & (r dev_F) & wait
echo "=== 全部完成 $(date +%H:%M)"
