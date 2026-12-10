#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
E=src/experiments/e302_balanced_pool; PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python; export PYTHONPATH=src:.
$PY src/experiments/e225_follow_form/check_engine.py > $E/check_engine.log 2>&1 || { echo "引擎不一致" > $E/run.log; exit 1; }
echo "开始 $(date +%H:%M)" > $E/run.log
r() { $PY -m mtsql --config $E/e302t_$1.yaml > $E/run_$1.log 2>&1; echo "完成 $1 $(date +%H:%M)" >> $E/run.log; }
(r plan2_nt; r chainrw_nt) & (r a7_nt) & wait
echo "=== 生成完成 $(date +%H:%M)" >> $E/run.log
