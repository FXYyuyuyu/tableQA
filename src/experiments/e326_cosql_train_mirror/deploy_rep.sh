#!/bin/bash
# e326:簇内代表组件叠加到两数据集现役正式栈(均含 UNCAST=1)。组:u = UGROUND,un = UGROUND+NOJ2。A:SParC e325s1、CoSQL e325cu1。
source /data/fxy/workspace/text2sql-multiturn-GPT/src/experiments/e316_paper_runs/lib.sh
U=src/experiments/e326_cosql_train_mirror; P=src/experiments/e325_cosql_errors; C=src/experiments/e220_cosql; CJC=$E/chan_eval_cosql_r2p.json
export UNCAST=1
R=$(echo e316c_e055fp_lesson,e316c_plan2,e316c_edit,e316c_e170fix,e316c_e005,e318c_a7ng,e316c_chainrw,e316c_compedit | tr ',' '\n' | sed 's/^/e320cs_s_/' | paste -sd,)
XX=$(echo "$R" | tr ',' '\n' | awk '{printf "%s%d=%s", (NR>1?",":""), NR-1, $0}')
cdep() { local T=$1
  ( export DS=cosql CACHE=$C/cache_cosql.jsonl
    ( exec 9>/data/fxy/.chan_eval.lock; flock 9; mkdir -p $OUT
      ROUTE_SRC=det TAG=$T $PY src/experiments/e140_deterministic_route/multiswap_det.py --channel-json $CJC --x "$XX" > $U/stack_$T.log 2>&1
      cp $OUT/pred_${T}_X.sql $U/pred_${T}_S.sql )
    ROUTE_PATH=$E/empty_route.jsonl RUNS=$R CACHE_TAG=$T XPRED=$U/pred_${T}_S.sql OUTPRED=$U/pred_${T}_X.sql $PY $E/deploy_any.py 2>&1 | grep -v -i "warn\|AST v" > $U/deploy_$T.log
    env INPRED=$U/pred_${T}_X.sql $EQ W13=1 $PY $E/em_rewrite_abl.py dev $U/pred_${T}_em.sql > /dev/null 2>&1 ) }
echo "开始 $(date +%m-%d_%H:%M)" > $U/deploy_rep.log
( export UGROUND=1; deploy e326s2 "$RS" det; cp $E/pred_e326s2_em.sql $U/; cdep e326cu2 )
( export UGROUND=1 NOJ2=1; deploy e326s3 "$RS" det; cp $E/pred_e326s3_em.sql $U/; cdep e326cu3 )
echo "部署完成 $(date +%m-%d_%H:%M)" >> $U/deploy_rep.log
{ for k in 2:去依据缺失字面值 3:依据+去≥2连接先验; do n=${k%%:*}; d=${k#*:}
    echo "######## SParC $d(A = e325s1)"; cmp6 $P/pred_e325s1_em.sql $U/pred_e326s${n}_em.sql s_rep$n; imb $P/pred_e325s1_em.sql $U/pred_e326s${n}_em.sql "SParC $d"
    ( export DS=cosql CACHE=$C/cache_cosql.jsonl
      echo "######## CoSQL $d(A = e325cu1)"; cmp6 $P/pred_e325cu1_em.sql $U/pred_e326cu${n}_em.sql c_rep$n; imb $P/pred_e325cu1_em.sql $U/pred_e326cu${n}_em.sql "CoSQL $d" )
  done
  echo "Rose-SQL 8B SParC 65.75/78.72/72.73/50.00/62.56/55.21;CoSQL 63.16/74.48/68.62/36.18/50.85/41.30(QM-EM/QM-EX/QM-TS/IM-EM/IM-EX/IM-TS)"
} > $U/result_rep.log 2>&1
echo "全部完成 $(date +%m-%d_%H:%M)" >> $U/deploy_rep.log
