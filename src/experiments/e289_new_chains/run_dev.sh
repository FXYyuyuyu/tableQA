#!/bin/bash
# e289 部署版 dev 一次性检验(只在 train 门通过后运行):7 链同步 → 部署栈 → e286 写法多数代表 → EM 改写 W1–W6 + H1b → 官方六指标,对 e286
# 用法:run_dev.sh <tag> <槽 0 运行名>(e289s e289d_e055fp_check / e289s7 e215d_e055fp_lessonfirst)
cd /data/fxy/workspace/text2sql-multiturn-GPT
E=src/experiments/e289_new_chains; PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python; export PYTHONPATH=src:.
T=$1; S0=$2; SC=src/experiments/e237_sync_consensus/sync_consensus.py
$PY src/experiments/e225_follow_form/check_engine.py > $E/check_engine_dev.log 2>&1 || { echo "引擎不一致" >> $E/run_dev.log; exit 1; }
$PY $SC dev --mode replace --tag $T --min_votes ${MV:-5} --pool_replace 0=$S0,7=NONE > $E/sync_dev_$T.log 2>&1
echo "完成 dev 同步 $T $(date +%H:%M)" >> $E/run_dev.log
R="${T}_${S0},${T}_e139_plan2,${T}_e139_edit,${T}_e224d_e170_fix,${T}_e139_e005,${T}_e179d_opfirst_a7,${T}_e142_chainrw_bankv2"
X=$(echo "$R" | tr ',' '\n' | awk '{printf "%s%d=%s", (NR>1?",":""), NR-1, $0}'),7=NONE
src/experiments/e268_value_audit/stack_r2p.sh $T "$X" > $E/stack_dev_$T.log 2>&1
RUNS=$R,e241_e224d_compedit_fix DROP=7 CACHE_TAG=sync_$T XPRED=src/experiments/e236_pool_prev_hint/out/pred_${T}_X.sql OUTPRED=$E/pred_${T}_X.sql \
  $PY src/experiments/e286_em_select/deploy.py 2>&1 | grep -v -i "warn\|AST v" > $E/deploy_dev_$T.log
INPRED=$E/pred_${T}_X.sql W4=1 W5=1 W5B=1 W6=1 $PY src/experiments/e242_first_em/em_rewrite.py dev $E/pred_${T}_em6.sql > /dev/null 2>&1
B=src/experiments/e286_em_select/pred_e286_em6.sql
{ $PY src/experiments/e160_shape_values/compare_h1.py $B $E/pred_${T}_em6.sql $T 2>&1 | grep -v "Warning\|it/s" | head -8; $PY src/experiments/e182_e170_a7/im_boot.py $B $E/pred_${T}_em6.sql "$T vs e286" 2>&1 | grep -v -i warn; } > $E/result_dev_$T.log
echo "=== 全部完成 $T $(date +%H:%M)" >> $E/run_dev.log
