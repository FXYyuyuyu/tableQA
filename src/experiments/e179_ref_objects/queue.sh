#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
D=src/experiments/e179_ref_objects
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python
PYTHONPATH=src:. $PY -m mtsql --config $D/e179_$1.yaml 2>&1 | grep -aE "Error|Traceback" | head -2
echo "=== 生成完成 $(date +%H:%M:%S)"
