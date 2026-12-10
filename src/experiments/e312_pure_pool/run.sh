#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
E=src/experiments/e312_pure_pool; PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python; export PYTHONPATH=src:.
SC=src/experiments/e237_sync_consensus/sync_consensus.py
$PY src/experiments/e225_follow_form/check_engine.py > $E/check_engine.log 2>&1 || { echo "引擎不一致" > $E/run.log; exit 1; }
echo "开始 $(date +%H:%M)" > $E/run.log
r() { $PY -m mtsql --config $E/$1.yaml > $E/run_$1.log 2>&1; echo "完成 $1 $(date +%H:%M)" >> $E/run.log; }
(r e312d_p0; r e312t_p0) & (r e312d_p3; r e312t_p3) & (r e312d_p5; r e312t_p5) & (r e312d_p7) & wait
echo "=== 生成完成 $(date +%H:%M)" >> $E/run.log
( SYNC_BASE_URL=http://localhost:8017/v1 $PY $SC train --mode replace --tag e312s --min_votes 5 --pool_replace 0=e312t_p0,3=e312t_p3,5=e312t_p5 > $E/sync_train.log 2>&1; echo "完成 train 同步 $(date +%H:%M)" >> $E/run.log ) &
( SYNC_BASE_URL=http://localhost:8018/v1 $PY $SC dev --mode replace --tag e312s --min_votes 5 --pool_replace 0=e312d_p0,3=e312d_p3,5=e312d_p5,7=e312d_p7 > $E/sync_dev.log 2>&1; echo "完成 dev 同步 $(date +%H:%M)" >> $E/run.log ) &
wait
echo "=== 同步完成 $(date +%H:%M)" >> $E/run.log
