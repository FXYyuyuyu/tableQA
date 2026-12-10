#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
S=/tmp/claude-1008/-data-fxy-workspace-text2sql-multiturn-GPT/a298f15e-510b-4d56-90af-0f2b87b1e008/scratchpad/e119
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python
export PYTHONPATH=src:.
for cfg in e119a_edit_think e119b_rewrite_fp; do
  echo "=== $(date +%H:%M:%S) 开始 $cfg"
  $PY -u -m mtsql --config src/configs/$cfg.yaml > $S/$cfg.log 2>&1
  echo "=== $(date +%H:%M:%S) 完成 $cfg  $(grep metrics $S/$cfg.log | tail -1 | cut -c1-120)"
done
echo "=== 完成 $(date +%H:%M:%S)"
