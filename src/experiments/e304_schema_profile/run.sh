#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
E=src/experiments/e304_schema_profile; PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python; export PYTHONPATH=src:.
echo "开始 $(date +%H:%M)" > $E/run.log
r() { $PY -m mtsql --config $E/$1.yaml > $E/run_$1.log 2>&1; echo "完成 $1 $(date +%H:%M)" >> $E/run.log; }
(r e304t_e005_prof; ) & (r e304t_e055fp_prof) & wait
echo "=== 生成完成 $(date +%H:%M)" >> $E/run.log
