#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
E=src/experiments/e260_first_prog; PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python; export PYTHONPATH=src:.
$PY src/experiments/e225_follow_form/check_engine.py > $E/check_engine.log 2>&1 || { echo "引擎不一致"; exit 1; }
r() { $PY -m mtsql --config $E/$1.yaml > $E/run_$1.log 2>&1; echo "完成 $1 $(date +%H:%M)"; }
(r e260t_base_e055fp; r e260t_prog_e055fp) & (r e260t_base_e170; r e260t_prog_e170) & wait
echo "=== 全部完成"
