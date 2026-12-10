#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
E=src/experiments/e245_consistent_history
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python
export PYTHONPATH=src:.
$PY src/experiments/e225_follow_form/check_engine.py > $E/check_engine.log 2>&1 || { echo "引擎不一致,停止"; exit 1; }
($PY src/experiments/e237_sync_consensus/sync_consensus.py dev --mode replace --min_votes 5 --style sqlonly --tag e245s > $E/run_s.log 2>&1) &
($PY src/experiments/e237_sync_consensus/sync_consensus.py dev --mode replace --min_votes 5 --style block --tag e245b > $E/run_b.log 2>&1) &
wait
for T in e245s e245b; do
  X=""; i=0
  for r in e215d_e055fp_lessonfirst e139_plan2 e139_edit e224d_e170_fix e139_e005 e179d_opfirst_a7 e142_chainrw_bankv2 e224d_compedit_fix; do
    X="$X$([ $i -gt 0 ] && echo ,)$i=${T}_$r"; i=$((i+1))
  done
  src/experiments/e236_pool_prev_hint/stack.sh $T "$X"
  INPRED=src/experiments/e236_pool_prev_hint/out/pred_${T}_X.sql W4=1 W5=1 $PY src/experiments/e242_first_em/em_rewrite.py dev $E/pred_${T}_em.sql > /dev/null 2>&1
  echo "=== $T(+EM 改写)对 e241(+EM 改写)"
  $PY src/experiments/e160_shape_values/compare_h1.py src/experiments/e242_first_em/pred_e241_em45.sql $E/pred_${T}_em.sql ${T}em 2>&1 | grep -v "Warning\|it/s" | head -8
  $PY src/experiments/e182_e170_a7/im_boot.py src/experiments/e242_first_em/pred_e241_em45.sql $E/pred_${T}_em.sql "$T vs e241" 2>&1 | grep -v -i warn
done
echo "=== 完成 $(date +%H:%M)"
