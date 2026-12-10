#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
E=src/experiments/e229_first_reflect
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python
until grep -q "=== 评估完成" $E/run.log; do sleep 30; done
r() { PYTHONPATH=src:. $PY -m mtsql --config $E/$1.yaml >> $E/run_$1.log 2>&1; echo "完成 $1 $(date +%H:%M)"; }
(r dev_D) & (r dev_E) & wait
echo "=== 全部完成 $(date +%H:%M)"
