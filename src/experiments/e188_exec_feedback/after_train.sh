#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
D=src/experiments/e188_exec_feedback
until grep -q "全部完成" $D/run_flag_train.log; do sleep 30; done
GATE_TAG=flag SPLITS=train PYTHONPATH=src:. /home/fxy/software/miniconda3/envs/CoE-SQL/bin/python src/experiments/e184_sync_gate/diag.py 2>&1 | grep -v -i warn > $D/diag_flag_train.log
echo "=== 完成 $(date +%H:%M:%S)" >> $D/diag_flag_train.log
