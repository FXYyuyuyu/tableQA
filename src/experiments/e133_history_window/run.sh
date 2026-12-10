#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
D=src/experiments/e133_history_window
for c in e133c_chainrw_demos e133a_e057fp_win1 e133b_e055fp_win1; do
  echo "=== $(date +%H:%M:%S) 开始 $c"
  PYTHONPATH=src:. /home/fxy/software/miniconda3/envs/CoE-SQL/bin/python -m mtsql --config $D/$c.yaml 2>&1 | grep "metrics" | head -1
  echo "=== $(date +%H:%M:%S) 完成 $c"
done
echo "=== 全部完成"
