#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
E=src/experiments/e253_shape_all
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python
export PYTHONPATH=src:.
until grep -q "全部完成" $E/queue.log; do sleep 60; done
$PY src/experiments/e225_follow_form/check_engine.py > $E/check_engine_dev.log 2>&1 || { echo "引擎不一致"; exit 1; }
$PY src/experiments/e237_sync_consensus/sync_consensus.py dev --mode replace --min_votes 5 --pool_replace "0=e253d_e055fp,3=e253d_e170,4=e253d_e005,7=e253d_compedit" --tag e253d5 > $E/run_sync_dev.log 2>&1; echo "完成 sync dev $(date +%m-%d_%H:%M)"
T=e253d5; X="0=${T}_e253d_e055fp,1=${T}_e139_plan2,2=${T}_e139_edit,3=${T}_e253d_e170,4=${T}_e253d_e005,5=${T}_e179d_opfirst_a7,6=${T}_e142_chainrw_bankv2,7=${T}_e253d_compedit"
src/experiments/e236_pool_prev_hint/stack.sh $T "$X" > $E/stack_$T.out 2>&1
INPRED=src/experiments/e236_pool_prev_hint/out/pred_${T}_X.sql W4=1 W5=1 W5B=1 W6=1 $PY src/experiments/e242_first_em/em_rewrite.py dev $E/pred_${T}_em6.sql > /dev/null 2>&1
B=src/experiments/e242_first_em/pred_e241_em6.sql
{ echo "=== $T(+EM6)对 现部署 e241(+EM6)"; $PY src/experiments/e160_shape_values/compare_h1.py $B $E/pred_${T}_em6.sql $T 2>&1 | grep -v "Warning\|it/s" | head -8;
  $PY src/experiments/e182_e170_a7/im_boot.py $B $E/pred_${T}_em6.sql "$T vs e241em6" 2>&1 | grep -v -i warn; } > $E/dev_result.log
echo "=== 完成 $(date +%m-%d_%H:%M)"
