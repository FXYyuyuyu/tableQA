#!/bin/bash
# e289 dev 归因诊断(不用于选配置):e241 原 8 链池只去槽 7 → 部署栈 → e286 代表 → EM6 + H1b → 对 e286
cd /data/fxy/workspace/text2sql-multiturn-GPT
E=src/experiments/e289_new_chains; PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python; export PYTHONPATH=src:.
T=e289a7
R=e241_e215d_e055fp_lessonfirst,e241_e139_plan2,e241_e139_edit,e241_e224d_e170_fix,e241_e139_e005,e241_e179d_opfirst_a7,e241_e142_chainrw_bankv2
X=$(echo "$R" | tr ',' '\n' | awk '{printf "%s%d=%s", (NR>1?",":""), NR-1, $0}'),7=NONE
src/experiments/e268_value_audit/stack_r2p.sh $T "$X" > $E/stack_dev_$T.log 2>&1
RUNS=$R,e241_e224d_compedit_fix DROP=7 CACHE_TAG=sync_$T XPRED=src/experiments/e236_pool_prev_hint/out/pred_${T}_X.sql OUTPRED=$E/pred_${T}_X.sql \
  $PY src/experiments/e286_em_select/deploy.py 2>&1 | grep -v -i "warn\|AST v" > $E/deploy_dev_$T.log
INPRED=$E/pred_${T}_X.sql W4=1 W5=1 W5B=1 W6=1 $PY src/experiments/e242_first_em/em_rewrite.py dev $E/pred_${T}_em6.sql > /dev/null 2>&1
B=src/experiments/e286_em_select/pred_e286_em6.sql
{ $PY src/experiments/e160_shape_values/compare_h1.py $B $E/pred_${T}_em6.sql $T 2>&1 | grep -v "Warning\|it/s" | head -8; $PY src/experiments/e182_e170_a7/im_boot.py $B $E/pred_${T}_em6.sql "$T vs e286" 2>&1 | grep -v -i warn; } > $E/result_dev_$T.log
echo "=== 完成 $(date +%H:%M)" >> $E/result_dev_$T.log
