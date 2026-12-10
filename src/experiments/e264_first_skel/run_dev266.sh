#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
E=src/experiments/e264_first_skel; PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python; export PYTHONPATH=src:.
r() { $PY -m mtsql --config $E/$1.yaml > $E/run_$1.log 2>&1; echo "完成 $1 $(date +%H:%M)"; }
(r e266d_role_e055fp) & (r e266d_role_e170) & wait
echo "=== 全部完成 $(date +%H:%M)"
