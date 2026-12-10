#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
for c in A1 A2; do
  echo "=== $(date +%H:%M:%S) 生成 train $c"
  PYTHONPATH=src:. /home/fxy/software/miniconda3/envs/CoE-SQL/bin/python -m mtsql --config src/experiments/e176_op_first/e176_train_$c.yaml 2>&1 | grep -aE "Error|Traceback" | head -2
done
echo "=== 全部完成 $(date +%H:%M:%S)"
