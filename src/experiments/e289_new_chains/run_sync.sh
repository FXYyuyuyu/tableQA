#!/bin/bash
# e289 部署版:7 链同步共识。8017 = train e289s;8018 = dev 原始运行(不评估)→ train e289s7(归因对照)
cd /data/fxy/workspace/text2sql-multiturn-GPT
E=src/experiments/e289_new_chains; PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python; export PYTHONPATH=src:.
SC=src/experiments/e237_sync_consensus/sync_consensus.py
$PY src/experiments/e225_follow_form/check_engine.py > $E/check_engine2.log 2>&1 || { echo "引擎不一致" > $E/run2.log; exit 1; }
echo "开始 $(date +%H:%M)" > $E/run2.log
( $PY $SC train --mode replace --tag e289s --min_votes 5 --pool_replace 0=e289_e055fp_check,7=NONE > $E/sync_train_e289s.log 2>&1; echo "完成 train e289s $(date +%H:%M)" >> $E/run2.log ) &
( $PY -m mtsql --config $E/e289d_e055fp_check.yaml > $E/run_e289d_e055fp_check.log 2>&1; echo "完成 dev 原始 e289d $(date +%H:%M)" >> $E/run2.log
  SYNC_BASE_URL=http://localhost:8018/v1 $PY $SC train --mode replace --tag e289s7 --min_votes 5 --pool_replace 7=NONE > $E/sync_train_e289s7.log 2>&1; echo "完成 train e289s7 $(date +%H:%M)" >> $E/run2.log ) &
wait
$PY $E/eval_sync.py e289s,e289s7 2>&1 | grep -v -i "warn\|AST v" > $E/result_sync_train.log
echo "=== 全部完成 $(date +%H:%M)" >> $E/run2.log
