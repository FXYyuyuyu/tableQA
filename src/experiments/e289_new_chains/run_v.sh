#!/bin/bash
# e289v:V / 空结果核对修正后,train 单链重跑(对照 e289_e055fp_check 与 e284_base)
cd /data/fxy/workspace/text2sql-multiturn-GPT
E=src/experiments/e289_new_chains; PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python; export PYTHONPATH=src:.
$PY src/experiments/e225_follow_form/check_engine.py > $E/check_engine_v.log 2>&1 || { echo "引擎不一致" > $E/run_v.log; exit 1; }
$PY -m mtsql --config $E/e289v_e055fp_check.yaml > $E/run_e289v.log 2>&1
echo "=== 完成 $(date +%H:%M)" >> $E/run_v.log
