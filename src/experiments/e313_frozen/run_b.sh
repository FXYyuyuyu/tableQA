#!/bin/bash
# e313b:只去槽 7 形状修正(保留 A7 门控)—— 与 e313(两项都去)对照
cd /data/fxy/workspace/text2sql-multiturn-GPT
E=src/experiments/e313_frozen; PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python; export PYTHONPATH=src:.
echo "开始 b $(date +%H:%M)" >> $E/run.log
$PY src/experiments/e237_sync_consensus/sync_consensus.py dev --mode replace --tag e313b --min_votes 5 --pool_replace 7=e312d_p7 > $E/sync_dev_b.log 2>&1
echo "完成 b 同步 $(date +%H:%M)" >> $E/run.log
export NO_PRUNE=1
R=e313b_e215d_e055fp_lessonfirst,e313b_e139_plan2,e313b_e139_edit,e313b_e224d_e170_fix,e313b_e139_e005,e313b_e179d_opfirst_a7,e313b_e142_chainrw_bankv2,e313b_e312d_p7
X=$(echo "$R" | tr ',' '\n' | awk '{printf "%s%d=%s", (NR>1?",":""), NR-1, $0}')
src/experiments/e268_value_audit/stack_r2p.sh e313b "$X" > $E/stack_b.log 2>&1
RUNS=$R CACHE_TAG=e313b XPRED=src/experiments/e236_pool_prev_hint/out/pred_e313b_X.sql OUTPRED=$E/pred_e313b_X.sql $PY src/experiments/e286_em_select/deploy.py 2>&1 | grep -v -i "warn\|AST v" > $E/deploy_b.log
INPRED=$E/pred_e313b_X.sql W4=1 W5=1 W5B=1 W6=1 W7=1 W9=1 W11=1 W12=1 W13=1 W15=1 $PY src/experiments/e242_first_em/em_rewrite.py dev $E/pred_e313b_em.sql > /dev/null 2>&1
B=src/experiments/e312_pure_pool/pred_cur_em.sql
{ echo "=== e313b(只去槽 7 形状修正)对 现役正式"; $PY src/experiments/e160_shape_values/compare_h1.py $B $E/pred_e313b_em.sql e313b 2>&1 | grep -v "Warning\|it/s" | head -8; $PY src/experiments/e182_e170_a7/im_boot.py $B $E/pred_e313b_em.sql "e313b vs 现役正式" 2>&1 | grep -v -i warn
  echo "=== e313(两项都去)对 e313b(只去槽 7)= A7 门控的作用"; $PY src/experiments/e160_shape_values/compare_h1.py $E/pred_e313b_em.sql $E/pred_e313_em.sql e313_vs_b 2>&1 | grep -v "Warning\|it/s" | sed -n 2,6p; } > $E/result_b.log
echo "=== b 完成 $(date +%H:%M)" >> $E/run.log
