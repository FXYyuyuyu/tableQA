#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
D=src/experiments/e139_pool_deterministic
for c in e139_plan2 e139_edit e139_e005 e139_e007 e139_rewrite e139_chainrw_b; do
  echo "=== $(date +%H:%M:%S) 开始 $c"
  PYTHONPATH=src:. /home/fxy/software/miniconda3/envs/CoE-SQL/bin/python -m mtsql --config $D/$c.yaml 2>&1 | grep "metrics" | head -1
  echo "=== $(date +%H:%M:%S) 完成 $c"
done
echo "=== 全部完成 $(date +%H:%M:%S)"
