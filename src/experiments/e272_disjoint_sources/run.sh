#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
E=src/experiments/e272_disjoint_sources; PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python; export PYTHONPATH=src:.
$PY src/experiments/e225_follow_form/check_engine.py > $E/check_engine.log 2>&1 || { echo "引擎不一致"; exit 1; }
$PY src/experiments/e237_sync_consensus/sync_consensus.py train --mode replace --min_votes 5 --force --workers 12 \
  --pool_replace "0=e272p_e216_e055fp_firstA,1=e272p_e147_plan2,3=e272p_e170_shapefirst_vhfollow,6=e272p_e147_chainrw_v2,7=e272p_e147_compedit" --tag e272 > $E/run_sync.log 2>&1
echo "=== 全部完成 $(date +%H:%M)"
