#!/bin/bash
# e289:train e289s 结束后立即在 8017 上跑归因对照 e289s7(run_sync.sh 里排在 dev 原始运行之后的那次会发现已完成而直接退出),随后评估 train
cd /data/fxy/workspace/text2sql-multiturn-GPT
E=src/experiments/e289_new_chains; PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python; export PYTHONPATH=src:.
SC=src/experiments/e237_sync_consensus/sync_consensus.py
until grep -q "完成 train e289s " $E/run2.log; do sleep 30; done
SYNC_BASE_URL=http://localhost:8017/v1 $PY $SC train --mode replace --tag e289s7 --min_votes 5 --pool_replace 7=NONE > $E/sync_train_e289s7_early.log 2>&1
echo "完成 train e289s7(8017 提前) $(date +%H:%M)" >> $E/run2.log
$PY $E/eval_sync.py e289s,e289s7 2>&1 | grep -v -i "warn\|AST v" > $E/result_sync_train.log
echo "=== train 评估完成 $(date +%H:%M)" >> $E/run2.log
