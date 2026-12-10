#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
E=src/experiments/e263_own_bank_deploy; PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python; export PYTHONPATH=src:.
$PY src/experiments/e225_follow_form/check_engine.py > $E/check_engine.log 2>&1 || { echo "引擎不一致"; exit 1; }
$PY src/experiments/e237_sync_consensus/sync_consensus.py dev --mode replace --min_votes 5 --force --workers 12 \
  --pool_replace "3=e263_own_e224d_e170_fix,4=e263_own_e139_e005,7=e263_own_e224d_compedit_fix" --tag e263 > $E/run_sync.log 2>&1
echo "完成 同步 $(date +%H:%M)"
CH="e215d_e055fp_lessonfirst e139_plan2 e139_edit e263_own_e224d_e170_fix e263_own_e139_e005 e179d_opfirst_a7 e142_chainrw_bankv2 e263_own_e224d_compedit_fix"
X=""; i=0; for c in $CH; do n=$(wc -l < src/runs/e263_$c/traces.jsonl); [ "$n" -eq 1203 ] || { echo "不完整 $c $n"; exit 1; }; X="$X$([ $i -gt 0 ] && echo ,)$i=e263_$c"; i=$((i+1)); done
src/experiments/e236_pool_prev_hint/stack.sh e263 "$X" > $E/stack.out 2>&1
INPRED=src/experiments/e236_pool_prev_hint/out/pred_e263_X.sql W4=1 W5=1 W5B=1 W6=1 $PY src/experiments/e242_first_em/em_rewrite.py dev $E/pred_e263_em6.sql > /dev/null 2>&1
B=src/experiments/e242_first_em/pred_e241_em6.sql
{ $PY src/experiments/e160_shape_values/compare_h1.py $B $E/pred_e263_em6.sql e263 2>&1 | grep -v "Warning\|it/s" | head -8; $PY src/experiments/e182_e170_a7/im_boot.py $B $E/pred_e263_em6.sql "e263 vs em6" 2>&1 | grep -v -i warn; } > $E/result.log
echo "=== 全部完成 $(date +%H:%M)"
