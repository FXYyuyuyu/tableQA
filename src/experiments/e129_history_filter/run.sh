#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
D=src/experiments/e129_history_filter
for c in e129a_e055fp_nothinkhist e129b_e057fp_nothinkhist e129c_compedit_nothinkhist e129d_e057fp_state \
         e129e_e055_nothinkhist e129f_e054_nothinkhist e129g_e056_nothinkhist e129h_e057_nothinkhist e129i_e020_nothinkhist; do
  echo "=== $(date +%H:%M:%S) 开始 $c"
  PYTHONPATH=src:. /home/fxy/software/miniconda3/envs/CoE-SQL/bin/python -m mtsql --config $D/$c.yaml 2>&1 | grep "metrics" | head -1
  echo "=== $(date +%H:%M:%S) 完成 $c"
done
echo "=== 全部完成"
