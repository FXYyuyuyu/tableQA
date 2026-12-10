#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
D=src/experiments/e130_partial_history
for c in e130a_e057fp_keeplast1 e130b_e020_keeplast1 e130c_e055_keeplast1 e130d_e057fp_think400 e130e_e020_think400; do
  echo "=== $(date +%H:%M:%S) 开始 $c"
  PYTHONPATH=src:. /home/fxy/software/miniconda3/envs/CoE-SQL/bin/python -m mtsql --config $D/$c.yaml 2>&1 | grep "metrics" | head -1
  echo "=== $(date +%H:%M:%S) 完成 $c"
done
echo "=== 全部完成"
