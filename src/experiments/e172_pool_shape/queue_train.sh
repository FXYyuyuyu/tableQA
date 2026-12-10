#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
echo "=== $(date +%H:%M:%S) 生成 train e172_poolshape"
PYTHONPATH=src:. /home/fxy/software/miniconda3/envs/CoE-SQL/bin/python -m mtsql --config src/experiments/e172_pool_shape/e172_train.yaml 2>&1 | grep -E "metrics|Error|Traceback" | head -2
echo "=== 全部完成 $(date +%H:%M:%S)"
