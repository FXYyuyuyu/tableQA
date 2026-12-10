#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
E=src/experiments/e236_pool_prev_hint
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python
r() { PYTHONPATH=src:. $PY -m mtsql --config $E/$1.yaml > $E/run_$1.log 2>&1; echo "完成 $1 $(date +%H:%M)"; }
(r dev_e170_replace) & (r dev_a7_replace) & (r dev_chainrw_replace) & wait
echo "=== 全部完成 $(date +%H:%M)"
