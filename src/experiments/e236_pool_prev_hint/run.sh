#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
E=src/experiments/e236_pool_prev_hint
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python
PYTHONPATH=src:. $PY -m mtsql --config $E/dev_hint.yaml > $E/run_dev_hint.log 2>&1
echo "=== 完成 $(date +%H:%M)"
