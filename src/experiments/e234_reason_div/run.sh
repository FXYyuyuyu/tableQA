#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
E=src/experiments/e234_reason_div
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python
export PYTHONPATH=src:.
r() { $PY -m mtsql --config $E/$1.yaml >> $E/run_$1.log 2>&1; echo "完成 $1 $(date +%H:%M)"; }
(r dev_ra) & (r dev_pandas) & (r dev_manual) & (r dev_nodemo) & wait
echo "=== 全部完成 $(date +%H:%M)"
