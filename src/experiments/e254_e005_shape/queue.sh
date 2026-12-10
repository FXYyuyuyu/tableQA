#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
E=src/experiments/e254_e005_shape
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python
export PYTHONPATH=src:.
$PY src/experiments/e225_follow_form/check_engine.py > $E/check_engine.log 2>&1 || { echo "引擎不一致"; exit 1; }
($PY src/experiments/e237_sync_consensus/sync_consensus.py train --mode replace --min_votes 5 --pool_replace "4=e253t_e005" --tag e254t5 > $E/run_sync_train.log 2>&1; echo "完成 sync train $(date +%m-%d_%H:%M)") &
($PY src/experiments/e237_sync_consensus/sync_consensus.py dev --mode replace --min_votes 5 --pool_replace "4=e253d_e005" --tag e254d5 > $E/run_sync_dev.log 2>&1; echo "完成 sync dev $(date +%m-%d_%H:%M)") &
wait
T=e254d5; X="0=${T}_e215d_e055fp_lessonfirst,1=${T}_e139_plan2,2=${T}_e139_edit,3=${T}_e224d_e170_fix,4=${T}_e253d_e005,5=${T}_e179d_opfirst_a7,6=${T}_e142_chainrw_bankv2,7=${T}_e224d_compedit_fix"
src/experiments/e236_pool_prev_hint/stack.sh $T "$X" > $E/stack_$T.out 2>&1
INPRED=src/experiments/e236_pool_prev_hint/out/pred_${T}_X.sql W4=1 W5=1 W5B=1 W6=1 $PY src/experiments/e242_first_em/em_rewrite.py dev $E/pred_${T}_em6.sql > /dev/null 2>&1
echo "=== 完成 $(date +%m-%d_%H:%M)"
