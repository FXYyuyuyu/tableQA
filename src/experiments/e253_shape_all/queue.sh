#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
E=src/experiments/e253_shape_all
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python
export PYTHONPATH=src:.
$PY src/experiments/e225_follow_form/check_engine.py > $E/check_engine.log 2>&1 || { echo "引擎不一致"; exit 1; }
r() { $PY -m mtsql --config $E/$1.yaml > $E/run_$1.log 2>&1; echo "完成 $1 $(date +%m-%d_%H:%M)"; }
(r e253t_e055fp) & (r e253t_e170) & wait
(r e253t_e005) & (r e253t_compedit) & wait
$PY src/experiments/e237_sync_consensus/sync_consensus.py train --mode replace --min_votes 5 --pool_replace "0=e253t_e055fp,3=e253t_e170,4=e253t_e005,7=e253t_compedit" --tag e253t5 > $E/run_sync_train.log 2>&1; echo "完成 sync train $(date +%m-%d_%H:%M)"
(r e253d_e055fp) & (r e253d_e170) & wait
(r e253d_e005) & (r e253d_compedit) & wait
echo "=== 全部完成 $(date +%m-%d_%H:%M)"
