#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
D=src/experiments/e138_window_deterministic
for c in e138a_full_hist e138b_win1; do
  echo "=== $(date +%H:%M:%S) 开始 $c"
  PYTHONPATH=src:. /home/fxy/software/miniconda3/envs/CoE-SQL/bin/python -m mtsql --config $D/$c.yaml 2>&1 | grep "metrics" | head -1
  echo "=== $(date +%H:%M:%S) 完成 $c"
done
echo "=== 全部完成"
