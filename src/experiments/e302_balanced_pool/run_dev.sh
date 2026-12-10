#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
E=src/experiments/e302_balanced_pool; PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python; export PYTHONPATH=src:.
$PY src/experiments/e225_follow_form/check_engine.py > $E/check_engine_dev.log 2>&1 || { echo "引擎不一致(dev)" >> $E/run.log; exit 1; }
echo "dev 开始 $(date +%H:%M)" >> $E/run.log
r() { $PY -m mtsql --config $E/e302d_$1.yaml > $E/run_d_$1.log 2>&1; echo "完成 dev $1 $(date +%H:%M)" >> $E/run.log; }
r plan2_nt; r chainrw_nt; r a7_nt
$PY src/experiments/e237_sync_consensus/sync_consensus.py dev --mode replace --tag e302s --min_votes 5 \
  --pool_replace 2=e142_chainrw_bankv2,3=e179d_opfirst_a7,5=e302d_plan2_nt,6=e302d_chainrw_nt,7=e302d_a7_nt > $E/sync_dev.log 2>&1
echo "dev 同步完成 $(date +%H:%M)" >> $E/run.log
R=e302s_e215d_e055fp_lessonfirst,e302s_e139_plan2,e302s_e142_chainrw_bankv2,e302s_e179d_opfirst_a7,e302s_e139_e005,e302s_e302d_plan2_nt,e302s_e302d_chainrw_nt,e302s_e302d_a7_nt
X=$(echo "$R" | tr ',' '\n' | awk '{printf "%s%d=%s", (NR>1?",":""), NR-1, $0}')
src/experiments/e268_value_audit/stack_r2p.sh e302s "$X" > $E/stack_dev.log 2>&1
RUNS=$R CACHE_TAG=e302s XPRED=src/experiments/e236_pool_prev_hint/out/pred_e302s_X.sql OUTPRED=$E/pred_e302s_X.sql \
  $PY src/experiments/e286_em_select/deploy.py 2>&1 | grep -v -i "warn\|AST v" > $E/deploy_dev.log
INPRED=$E/pred_e302s_X.sql W4=1 W5=1 W5B=1 W6=1 W9=1 $PY src/experiments/e242_first_em/em_rewrite.py dev $E/pred_e302s_em6w9.sql > /dev/null 2>&1
B=src/experiments/e305_im_em/pred_e305_em6w9.sql
{ $PY src/experiments/e160_shape_values/compare_h1.py $B $E/pred_e302s_em6w9.sql e302s 2>&1 | grep -v "Warning\|it/s" | head -8; $PY src/experiments/e182_e170_a7/im_boot.py $B $E/pred_e302s_em6w9.sql "e302s vs e305" 2>&1 | grep -v -i warn; } > $E/result_dev.log
echo "=== dev 完成 $(date +%H:%M)" >> $E/run.log
