#!/bin/bash
# e326:复用 e326s4 / e326cu4 的 multiswap_det 输出(UNCAST+UGROUND+NOJ2+IXPREF),只重跑 e286 步(deploy_any)+ 写法改写。
# s5 = SParC 改用 deploy_any(带依据上下文,修正 deploy.py 未传 ctx);s6 = s5 + EMPREF;cu6 = CoSQL + EMPREF。A:SParC e325s1、CoSQL e325cu1;另对 s4 / cu4。
source /data/fxy/workspace/text2sql-multiturn-GPT/src/experiments/e316_paper_runs/lib.sh
U=src/experiments/e326_cosql_train_mirror; P=src/experiments/e325_cosql_errors; C=src/experiments/e220_cosql
export UNCAST=1 UGROUND=1 NOJ2=1 IXPREF=1
sdep() { local T=$1
  ROUTE_PATH=src/runs/e140_route_det/traces.jsonl RUNS=$RS CACHE_TAG=e326s4 XPRED=$E/pred_e326s4_S.sql OUTPRED=$U/pred_${T}_X.sql $PY $E/deploy_any.py 2>&1 | grep -v -i "warn\|AST v" > $U/deploy_$T.log
  env INPRED=$U/pred_${T}_X.sql $EQ W13=1 $PY src/experiments/e242_first_em/em_rewrite.py dev $U/pred_${T}_em.sql > /dev/null 2>&1; }
R=$(echo e316c_e055fp_lesson,e316c_plan2,e316c_edit,e316c_e170fix,e316c_e005,e318c_a7ng,e316c_chainrw,e316c_compedit | tr ',' '\n' | sed 's/^/e320cs_s_/' | paste -sd,)
echo "开始 $(date +%m-%d_%H:%M)" > $U/deploy_empref.log
sdep e326s5; ( export EMPREF=1; sdep e326s6 )
( export DS=cosql CACHE=$C/cache_cosql.jsonl EMPREF=1
  ROUTE_PATH=$E/empty_route.jsonl RUNS=$R CACHE_TAG=e326cu4 XPRED=$U/pred_e326cu4_S.sql OUTPRED=$U/pred_e326cu6_X.sql $PY $E/deploy_any.py 2>&1 | grep -v -i "warn\|AST v" > $U/deploy_e326cu6.log
  env INPRED=$U/pred_e326cu6_X.sql $EQ W13=1 $PY $E/em_rewrite_abl.py dev $U/pred_e326cu6_em.sql > /dev/null 2>&1 )
{ echo "######## SParC s5(deploy_any 带依据上下文)对 A = e325s1"; cmp6 $P/pred_e325s1_em.sql $U/pred_e326s5_em.sql s5
  echo "######## SParC s5 对 s4"; cmp6 $U/pred_e326s4_em.sql $U/pred_e326s5_em.sql s5v4
  echo "######## SParC s6(+EMPREF)对 A = e325s1"; cmp6 $P/pred_e325s1_em.sql $U/pred_e326s6_em.sql s6; imb $P/pred_e325s1_em.sql $U/pred_e326s6_em.sql "SParC s6"
  echo "######## SParC s6 对 s5"; cmp6 $U/pred_e326s5_em.sql $U/pred_e326s6_em.sql s6v5
  ( export DS=cosql CACHE=$C/cache_cosql.jsonl
    echo "######## CoSQL cu6(+EMPREF)对 A = e325cu1"; cmp6 $P/pred_e325cu1_em.sql $U/pred_e326cu6_em.sql cu6; imb $P/pred_e325cu1_em.sql $U/pred_e326cu6_em.sql "CoSQL cu6"
    echo "######## CoSQL cu6 对 cu4"; cmp6 $U/pred_e326cu4_em.sql $U/pred_e326cu6_em.sql cu6v4 )
} > $U/result_empref.log 2>&1
echo "全部完成 $(date +%m-%d_%H:%M)" >> $U/deploy_empref.log
