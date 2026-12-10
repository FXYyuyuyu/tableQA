#!/bin/bash
# e325:去 CAST 叠加到 CoSQL 现役最优 e320 统一共识(sql)池上;A = e320css 正式提交。
source /data/fxy/workspace/text2sql-multiturn-GPT/src/experiments/e316_paper_runs/lib.sh
U=src/experiments/e325_cosql_errors; C=src/experiments/e220_cosql; CJC=$E/chan_eval_cosql_r2p.json; V=src/experiments/e320_unified_consensus
export DS=cosql CACHE=$C/cache_cosql.jsonl UNCAST=1
R=$(echo e316c_e055fp_lesson,e316c_plan2,e316c_edit,e316c_e170fix,e316c_e005,e318c_a7ng,e316c_chainrw,e316c_compedit | tr ',' '\n' | sed 's/^/e320cs_s_/' | paste -sd,)
XX=$(echo "$R" | tr ',' '\n' | awk '{printf "%s%d=%s", (NR>1?",":""), NR-1, $0}'); T=e325cu1
( exec 9>/data/fxy/.chan_eval.lock; flock 9; mkdir -p $OUT
  ROUTE_SRC=det TAG=$T $PY src/experiments/e140_deterministic_route/multiswap_det.py --channel-json $CJC --x "$XX" > $U/stack_$T.log 2>&1
  cp $OUT/pred_${T}_X.sql $U/pred_${T}_S.sql )
ROUTE_PATH=$E/empty_route.jsonl RUNS=$R CACHE_TAG=$T XPRED=$U/pred_${T}_S.sql OUTPRED=$U/pred_${T}_X.sql $PY $E/deploy_any.py 2>&1 | grep -v -i "warn\|AST v" > $U/deploy_$T.log
env INPRED=$U/pred_${T}_X.sql $EQ W13=1 $PY $E/em_rewrite_abl.py dev $U/pred_${T}_em.sql > /dev/null 2>&1
{ echo "=== CoSQL e320 统一 sql + 去 CAST(A = e320css)"; cmp6 $V/pred_e320css_em.sql $U/pred_${T}_em.sql cu_cast; imb $V/pred_e320css_em.sql $U/pred_${T}_em.sql "e320css + 去 CAST"; echo 完成; } > $U/result_cast_e320.log 2>&1
