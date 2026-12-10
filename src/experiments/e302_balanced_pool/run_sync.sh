#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
E=src/experiments/e302_balanced_pool; PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python; export PYTHONPATH=src:.
$PY src/experiments/e225_follow_form/check_engine.py > $E/check_engine_sync.log 2>&1 || { echo "引擎不一致" >> $E/run.log; exit 1; }
echo "同步开始 $(date +%H:%M)" >> $E/run.log
$PY src/experiments/e237_sync_consensus/sync_consensus.py train --mode replace --tag e302s --min_votes 5 \
  --pool_replace 2=e147_chainrw_v2,3=e179_opfirst_a7,5=e302t_plan2_nt,6=e302t_chainrw_nt,7=e302t_a7_nt > $E/sync_train.log 2>&1
echo "同步完成 $(date +%H:%M)" >> $E/run.log
$PY $E/eval_sync.py 2>&1 | grep -v -i "warn\|AST v\|内聚度\|关系  \|执行签名  \|端到端\|^===\|^$" > $E/result_sync_train.log
echo "=== 同步评估完成 $(date +%H:%M)" >> $E/run.log
