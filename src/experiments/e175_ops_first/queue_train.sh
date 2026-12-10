#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
echo "=== $(date +%H:%M:%S) 生成 train e175_opsfirst"
PYTHONPATH=src:. /home/fxy/software/miniconda3/envs/CoE-SQL/bin/python -m mtsql --config src/experiments/e175_ops_first/e175_train.yaml 2>&1 | grep -E "metrics|Error|Traceback" | head -2
echo "=== 全部完成 $(date +%H:%M:%S)"
