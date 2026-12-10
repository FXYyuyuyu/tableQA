#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
E=src/experiments/e264_first_skel; PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python; export PYTHONPATH=src:.
r() { $PY -m mtsql --config $E/$1.yaml > $E/run_$1.log 2>&1; echo "完成 $1 $(date +%H:%M)"; }
(r e264t_skel_e055fp; r e266t_role_e055fp) & (r e264t_skel_e170; r e266t_role_e170) & wait
echo "=== 全部完成 $(date +%H:%M)"
