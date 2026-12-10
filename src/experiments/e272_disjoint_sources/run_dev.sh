#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
E=src/experiments/e272_disjoint_sources; PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python; export PYTHONPATH=src:.
$PY src/experiments/e225_follow_form/check_engine.py > $E/check_engine_dev.log 2>&1 || { echo "引擎不一致"; exit 1; }
$PY src/experiments/e237_sync_consensus/sync_consensus.py dev --mode replace --min_votes 5 --force --workers 12 \
  --pool_replace "0=e272d_e215d_e055fp_lessonfirst,1=e272d_e139_plan2,3=e272d_e224d_e170_fix,6=e272d_e142_chainrw_bankv2,7=e272d_e224d_compedit_fix" --tag e272 > $E/run_sync_dev.log 2>&1
echo "完成 同步 $(date +%H:%M)"
CH="e272d_e215d_e055fp_lessonfirst e272d_e139_plan2 e139_edit e272d_e224d_e170_fix e139_e005 e179d_opfirst_a7 e272d_e142_chainrw_bankv2 e272d_e224d_compedit_fix"
X=""; i=0; for c in $CH; do n=$(wc -l < src/runs/e272_$c/traces.jsonl); [ "$n" -eq 1203 ] || { echo "不完整 $c $n"; exit 1; }; X="$X$([ $i -gt 0 ] && echo ,)$i=e272_$c"; i=$((i+1)); done
src/experiments/e268_value_audit/stack_r2p.sh e272d "$X" > $E/stack_dev.out 2>&1
INPRED=src/experiments/e236_pool_prev_hint/out/pred_e272d_X.sql W4=1 W5=1 W5B=1 W6=1 $PY src/experiments/e242_first_em/em_rewrite.py dev $E/pred_e272d_em6.sql > /dev/null 2>&1
B=src/experiments/e268_value_audit/pred_e268_em6.sql
{ $PY src/experiments/e160_shape_values/compare_h1.py $B $E/pred_e272d_em6.sql e272d 2>&1 | grep -v "Warning\|it/s" | head -8; $PY src/experiments/e182_e170_a7/im_boot.py $B $E/pred_e272d_em6.sql "e272d vs e268" 2>&1 | grep -v -i warn; } > $E/result_dev.log
echo "=== 全部完成 $(date +%H:%M)"
