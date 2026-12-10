#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
E=src/experiments/e313_frozen; PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python; export PYTHONPATH=src:.
$PY src/experiments/e225_follow_form/check_engine.py > $E/check_engine.log 2>&1 || { echo "引擎不一致" > $E/run.log; exit 1; }
echo "开始 $(date +%H:%M)" > $E/run.log
$PY -m mtsql --config $E/e313d_p5.yaml > $E/run_e313d_p5.log 2>&1; echo "完成 e313d_p5 $(date +%H:%M)" >> $E/run.log
$PY src/experiments/e237_sync_consensus/sync_consensus.py dev --mode replace --tag e313s --min_votes 5 --pool_replace 5=e313d_p5,7=e312d_p7 > $E/sync_dev.log 2>&1
echo "完成 dev 同步 $(date +%H:%M)" >> $E/run.log
export NO_PRUNE=1
R=e313s_e215d_e055fp_lessonfirst,e313s_e139_plan2,e313s_e139_edit,e313s_e224d_e170_fix,e313s_e139_e005,e313s_e313d_p5,e313s_e142_chainrw_bankv2,e313s_e312d_p7
X=$(echo "$R" | tr ',' '\n' | awk '{printf "%s%d=%s", (NR>1?",":""), NR-1, $0}')
src/experiments/e268_value_audit/stack_r2p.sh e313 "$X" > $E/stack.log 2>&1
RUNS=$R CACHE_TAG=e313s XPRED=src/experiments/e236_pool_prev_hint/out/pred_e313_X.sql OUTPRED=$E/pred_e313_X.sql $PY src/experiments/e286_em_select/deploy.py 2>&1 | grep -v -i "warn\|AST v" > $E/deploy.log
INPRED=$E/pred_e313_X.sql W4=1 W5=1 W5B=1 W6=1 W7=1 W9=1 W11=1 W12=1 W13=1 W15=1 $PY src/experiments/e242_first_em/em_rewrite.py dev $E/pred_e313_em.sql > /dev/null 2>&1
B=src/experiments/e312_pure_pool/pred_cur_em.sql
{ $PY src/experiments/e160_shape_values/compare_h1.py $B $E/pred_e313_em.sql e313 2>&1 | grep -v "Warning\|it/s" | head -8; $PY src/experiments/e182_e170_a7/im_boot.py $B $E/pred_e313_em.sql "e313 vs 现役正式" 2>&1 | grep -v -i warn; } > $E/result.log
echo "=== 全部完成 $(date +%H:%M)" >> $E/run.log
