#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
E=src/experiments/e247_consensus_core
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python
export PYTHONPATH=src:.
S=src/experiments/e237_sync_consensus/sync_consensus.py
$PY src/experiments/e225_follow_form/check_engine.py > $E/check_engine.log 2>&1 || { echo "引擎不一致,停止"; exit 1; }
run() { $PY $S $1 --mode replace "${@:3}" --tag $2 > $E/run_$2.log 2>&1; echo "完成 $2 $(date +%m-%d_%H:%M)"; }
dev_eval() {
  T=$1; X=""; i=0
  for r in $2; do X="$X$([ $i -gt 0 ] && echo ,)$i=${T}_$r"; i=$((i+1)); done
  src/experiments/e236_pool_prev_hint/stack.sh $T "$X" > $E/stack_$T.out 2>&1
  INPRED=src/experiments/e236_pool_prev_hint/out/pred_${T}_X.sql W4=1 W5=1 $PY src/experiments/e242_first_em/em_rewrite.py dev $E/pred_${T}_em.sql > /dev/null 2>&1
  { echo "=== $T(+EM)对 e241(+EM)"; $PY src/experiments/e160_shape_values/compare_h1.py src/experiments/e242_first_em/pred_e241_em45.sql $E/pred_${T}_em.sql $T 2>&1 | grep -v "Warning\|it/s" | head -8;
    $PY src/experiments/e182_e170_a7/im_boot.py src/experiments/e242_first_em/pred_e241_em45.sql $E/pred_${T}_em.sql "$T vs e241" 2>&1 | grep -v -i warn; } >> $E/dev_results.log
}
DEVP="e215d_e055fp_lessonfirst e139_plan2 e139_edit e224d_e170_fix e139_e005 e179d_opfirst_a7 e142_chainrw_bankv2 e224d_compedit_fix"
DEVP7="e215d_e055fp_lessonfirst e139_plan2 e139_edit e224d_e170_fix e139_e005 e139_e007 e142_chainrw_bankv2 e224d_compedit_fix"
(run train e247t5 --min_votes 5) & (run dev e247noa7 --min_votes 5 --pool_replace 5=e139_e007) & wait
dev_eval e247noa7 "$DEVP7" &
(run train e247t4 --min_votes 4) & (run dev e247pr --min_votes 5 --prev_result) & wait
dev_eval e247pr "$DEVP" &
(run train e247t6 --min_votes 6) & (run dev e247all --min_votes 5 --all_turns) & wait
dev_eval e247all "$DEVP" &
(run train e247t7 --min_votes 7) & (run dev e247d4 --min_votes 4) & wait
dev_eval e247d4 "$DEVP" &
(run train e247t8 --min_votes 8) & (run dev e247d6 --min_votes 6) & wait
dev_eval e247d6 "$DEVP" &
(run train e247t0 --min_votes 0) & (run dev e247d7 --min_votes 7) & wait
dev_eval e247d7 "$DEVP" &
(run dev e247d8 --min_votes 8) & wait
dev_eval e247d8 "$DEVP"
wait
$PY $E/train_eval.py orig e247t0 e247t4 e247t5 e247t6 e247t7 e247t8 > $E/train_curve.log 2>&1
echo "=== 全部完成 $(date +%m-%d_%H:%M)"
