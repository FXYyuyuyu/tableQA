#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
D=src/experiments/e147_train_mirror
for c in e147_e055fp e147_e007 e147_plan2 e147_edit e147_e057fp e147_chainrw_v2 e147_compedit e147_e005 e147_allin; do
  echo "=== $(date +%H:%M:%S) 开始 $c"
  PYTHONPATH=src:. /home/fxy/software/miniconda3/envs/CoE-SQL/bin/python -m mtsql --config $D/$c.yaml 2>&1 | grep -E "wall_minutes" | grep -o "'wall_minutes_this_run': [0-9.]*"
  echo "=== $(date +%H:%M:%S) 完成 $c"
done
echo "=== 全部完成 $(date +%H:%M:%S)"
