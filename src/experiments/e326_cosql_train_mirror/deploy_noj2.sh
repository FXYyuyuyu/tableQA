#!/bin/bash
# e326:簇内代表先验去"≥2 连接 +1"(NOJ2=1)叠加到两个数据集现役正式栈(均已含 UNCAST=1)。A:SParC e325s1、CoSQL e325cu1。
source /data/fxy/workspace/text2sql-multiturn-GPT/src/experiments/e316_paper_runs/lib.sh
U=src/experiments/e326_cosql_train_mirror; P=src/experiments/e325_cosql_errors; C=src/experiments/e220_cosql; CJC=$E/chan_eval_cosql_r2p.json
export UNCAST=1 NOJ2=1
echo "开始 $(date +%m-%d_%H:%M)" > $U/deploy_noj2.log
deploy e326s1 "$RS" det; cp $E/pred_e326s1_em.sql $U/
R=$(echo e316c_e055fp_lesson,e316c_plan2,e316c_edit,e316c_e170fix,e316c_e005,e318c_a7ng,e316c_chainrw,e316c_compedit | tr ',' '\n' | sed 's/^/e320cs_s_/' | paste -sd,)
XX=$(echo "$R" | tr ',' '\n' | awk '{printf "%s%d=%s", (NR>1?",":""), NR-1, $0}'); T=e326cu1
( export DS=cosql CACHE=$C/cache_cosql.jsonl
  ( exec 9>/data/fxy/.chan_eval.lock; flock 9; mkdir -p $OUT
    ROUTE_SRC=det TAG=$T $PY src/experiments/e140_deterministic_route/multiswap_det.py --channel-json $CJC --x "$XX" > $U/stack_$T.log 2>&1
    cp $OUT/pred_${T}_X.sql $U/pred_${T}_S.sql )
  ROUTE_PATH=$E/empty_route.jsonl RUNS=$R CACHE_TAG=$T XPRED=$U/pred_${T}_S.sql OUTPRED=$U/pred_${T}_X.sql $PY $E/deploy_any.py 2>&1 | grep -v -i "warn\|AST v" > $U/deploy_$T.log
  env INPRED=$U/pred_${T}_X.sql $EQ W13=1 $PY $E/em_rewrite_abl.py dev $U/pred_${T}_em.sql > /dev/null 2>&1 )
echo "部署完成 $(date +%m-%d_%H:%M)" >> $U/deploy_noj2.log
{ echo "######## SParC(A = e325s1 = e313b + 去 CAST)"; cmp6 $P/pred_e325s1_em.sql $U/pred_e326s1_em.sql s_noj2; imb $P/pred_e325s1_em.sql $U/pred_e326s1_em.sql "SParC 去≥2连接先验"
  ( export DS=cosql CACHE=$C/cache_cosql.jsonl
    echo "######## CoSQL(A = e325cu1 = e320 统一 sql + 去 CAST)"; cmp6 $P/pred_e325cu1_em.sql $U/pred_e326cu1_em.sql c_noj2; imb $P/pred_e325cu1_em.sql $U/pred_e326cu1_em.sql "CoSQL 去≥2连接先验" )
} > $U/result_noj2.log 2>&1
echo "全部完成 $(date +%m-%d_%H:%M)" >> $U/deploy_noj2.log
