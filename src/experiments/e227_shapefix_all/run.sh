#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
E=src/experiments/e227_shapefix_all
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python
r() { PYTHONPATH=src:. $PY -m mtsql --config $E/$1.yaml >> $E/run_$1.log 2>&1; echo "完成 $1 $(date +%H:%M)"; }
for x in dev_plan2 dev_e005 dev_chainrw_bankv2 dev_edit; do r $x & done; wait
echo "=== 全部完成 $(date +%H:%M)"
