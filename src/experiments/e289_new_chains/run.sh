#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
E=src/experiments/e289_new_chains; PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python; export PYTHONPATH=src:.
$PY src/experiments/e225_follow_form/check_engine.py > $E/check_engine.log 2>&1 || { echo "引擎不一致" > $E/run.log; exit 1; }
r() { $PY -m mtsql --config $E/$1.yaml > $E/run_$1.log 2>&1; echo "完成 $1 $(date +%H:%M)" >> $E/run.log; }
(r e289_e055fp_check) & (r e289_compedit_check) & wait
echo "=== 全部完成 $(date +%H:%M)" >> $E/run.log
