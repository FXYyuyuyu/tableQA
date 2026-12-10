#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
E=src/experiments/e294_sync4; PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python; export PYTHONPATH=src:.
SC=src/experiments/e237_sync_consensus/sync_consensus.py
$PY src/experiments/e225_follow_form/check_engine.py > $E/check_engine.log 2>&1 || { echo "引擎不一致" > $E/run.log; exit 1; }
echo "开始 $(date +%H:%M)" > $E/run.log
( SYNC_BASE_URL=http://localhost:8017/v1 $PY $SC train --mode replace --tag e294a --min_votes 4 --pool_replace 0=e289v_e055fp_check,7=NONE > $E/sync_a.log 2>&1; echo "完成 a $(date +%H:%M)" >> $E/run.log ) &
( SYNC_BASE_URL=http://localhost:8018/v1 $PY $SC train --mode replace --tag e294b --min_votes 4 --pool_replace 7=NONE > $E/sync_b.log 2>&1; echo "完成 b $(date +%H:%M)" >> $E/run.log ) &
wait
echo "=== 同步完成 $(date +%H:%M)" >> $E/run.log
