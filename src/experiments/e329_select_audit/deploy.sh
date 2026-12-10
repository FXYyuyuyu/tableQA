#!/bin/bash
# e329:去掉留一检验中"四缓存均不降"的两条选择规则(空结果回退 NOFB、R4 降级 NOR4PREF),两数据集正式栈；基线 = e326 现役(U+NOJ2+IX+UNCAST)。
source /data/fxy/workspace/text2sql-multiturn-GPT/src/experiments/e316_paper_runs/lib.sh
U=src/experiments/e326_cosql_train_mirror; V=src/experiments/e329_select_audit; C=src/experiments/e220_cosql; CJC=$E/chan_eval_cosql_r2p.json
export UNCAST=1 UGROUND=1 NOJ2=1 IXPREF=1
R=$(echo e316c_e055fp_lesson,e316c_plan2,e316c_edit,e316c_e170fix,e316c_e005,e318c_a7ng,e316c_chainrw,e316c_compedit | tr ',' '\n' | sed 's/^/e320cs_s_/' | paste -sd,)
XX=$(echo "$R" | tr ',' '\n' | awk '{printf "%s%d=%s", (NR>1?",":""), NR-1, $0}')
cdep() { local T=$1
  ( export DS=cosql CACHE=$C/cache_cosql.jsonl
    ( exec 9>/data/fxy/.chan_eval.lock; flock 9; mkdir -p $OUT
      ROUTE_SRC=det TAG=$T $PY src/experiments/e140_deterministic_route/multiswap_det.py --channel-json $CJC --x "$XX" > $V/stack_$T.log 2>&1
      cp $OUT/pred_${T}_X.sql $V/pred_${T}_S.sql )
    ROUTE_PATH=$E/empty_route.jsonl RUNS=$R CACHE_TAG=$T XPRED=$V/pred_${T}_S.sql OUTPRED=$V/pred_${T}_X.sql $PY $E/deploy_any.py 2>&1 | grep -v -i "warn\|AST v" > $V/deploy_$T.log
    env INPRED=$V/pred_${T}_X.sql $EQ W13=1 $PY $E/em_rewrite_abl.py dev $V/pred_${T}_em.sql > /dev/null 2>&1 ) }
echo "开始 $(date +%m-%d_%H:%M)" > $V/deploy.log
for v in "f:NOFB=1" "r:NOR4PREF=1" "b:NOFB=1 NOR4PREF=1"; do n=${v%%:*}; ( for kv in ${v#*:}; do export "$kv"; done; deploy e329s$n "$RS" det; cp $E/pred_e329s${n}_em.sql $V/; cdep e329c$n ); echo "完成 $n $(date +%m-%d_%H:%M)" >> $V/deploy.log; done
{ for v in f:去空结果回退 r:去R4降级 b:两条都去; do n=${v%%:*}; d=${v#*:}
    echo "######## SParC $d(对 e326s4)"; cmp6 $U/pred_e326s4_em.sql $V/pred_e329s${n}_em.sql s329$n; imb $U/pred_e326s4_em.sql $V/pred_e329s${n}_em.sql "SParC $d"
    ( export DS=cosql CACHE=$C/cache_cosql.jsonl
      echo "######## CoSQL $d(对 e326cu4)"; cmp6 $U/pred_e326cu4_em.sql $V/pred_e329c${n}_em.sql c329$n; imb $U/pred_e326cu4_em.sql $V/pred_e329c${n}_em.sql "CoSQL $d" )
  done
  echo "Rose-SQL 8B SParC 65.75/78.72/72.73/50.00/62.56/55.21;CoSQL 63.16/74.48/68.62/36.18/50.85/41.30(QM-EM/QM-EX/QM-TS/IM-EM/IM-EX/IM-TS)"
} > $V/result.log 2>&1
echo "全部完成 $(date +%m-%d_%H:%M)" >> $V/deploy.log
