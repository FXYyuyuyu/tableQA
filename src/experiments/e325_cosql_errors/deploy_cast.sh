#!/bin/bash
# e325:去 CAST 接入正式栈(UNCAST=1:multiswap_det 与 sel 的候选在 R1/R2/R4 之后去 CAST,再投票 → e286 → 写法改写 + H1b)。
# 先用相同命令不开 UNCAST 复现基线(核对与冻结提交逐行一致),再开 UNCAST。SParC = e313b 冻结池(含路由);CoSQL = e316cfz 冻结池(无路由)。
source /data/fxy/workspace/text2sql-multiturn-GPT/src/experiments/e316_paper_runs/lib.sh
U=src/experiments/e325_cosql_errors; C=src/experiments/e220_cosql; CJC=$E/chan_eval_cosql_r2p.json
cdeploy() {
  local T=$1 R=$2
  local XX=$(echo "$R" | tr ',' '\n' | awk '{printf "%s%d=%s", (NR>1?",":""), NR-1, $0}')
  ( exec 9>/data/fxy/.chan_eval.lock; flock 9; mkdir -p $OUT
    ROUTE_SRC=det TAG=$T $PY src/experiments/e140_deterministic_route/multiswap_det.py --channel-json $CJC --x "$XX" > $U/stack_$T.log 2>&1
    cp $OUT/pred_${T}_X.sql $U/pred_${T}_S.sql )
  ROUTE_PATH=$E/empty_route.jsonl RUNS=$R CACHE_TAG=$T XPRED=$U/pred_${T}_S.sql OUTPRED=$U/pred_${T}_X.sql $PY $E/deploy_any.py 2>&1 | grep -v -i "warn\|AST v" > $U/deploy_$T.log
  env INPRED=$U/pred_${T}_X.sql $EQ W13=1 $PY $E/em_rewrite_abl.py dev $U/pred_${T}_em.sql > /dev/null 2>&1
}
same() { cmp -s $1 $2 && echo "复现一致:$2" || echo "复现不一致:$2 与 $1 差 $(diff $1 $2 | grep -c '^<') 行"; }
CRS=$(echo e316c_e055fp_lesson,e316c_plan2,e316c_edit,e316c_e170fix,e316c_e005,e316c_a7,e316c_chainrw,e316c_compedit | tr ',' '\n' | sed 's/^/e316cs_/' | paste -sd,)
echo "开始 $(date +%m-%d_%H:%M)" > $U/deploy_cast.log
deploy e325s0 "$RS" det; cp $E/pred_e325s0_em.sql $U/
( export UNCAST=1; deploy e325s1 "$RS" det ); cp $E/pred_e325s1_em.sql $U/
echo "SParC 完成 $(date +%m-%d_%H:%M)" >> $U/deploy_cast.log
( export DS=cosql CACHE=$C/cache_cosql.jsonl
  cdeploy e325c0 "$CRS"; ( export UNCAST=1; cdeploy e325c1 "$CRS" ) )
echo "CoSQL 部署完成 $(date +%m-%d_%H:%M)" >> $U/deploy_cast.log
{ echo "######## SParC(A = e313b 冻结正式提交)"; same $B $U/pred_e325s0_em.sql
  echo "=== 去 CAST"; cmp6 $B $U/pred_e325s1_em.sql s_cast; imb $B $U/pred_e325s1_em.sql "SParC 去 CAST vs 冻结"
  ( export DS=cosql CACHE=$C/cache_cosql.jsonl
    echo "######## CoSQL(A = e316cfz 冻结正式提交)"; same $E/pred_e316cfz_em.sql $U/pred_e325c0_em.sql
    echo "=== 去 CAST"; cmp6 $E/pred_e316cfz_em.sql $U/pred_e325c1_em.sql c_cast; imb $E/pred_e316cfz_em.sql $U/pred_e325c1_em.sql "CoSQL 去 CAST vs 冻结" )
  echo "Rose-SQL 8B SParC 65.75/78.72/72.73/50.00/62.56/55.21;CoSQL 63.16/74.48/68.62/36.18/50.85/41.30(列序 QM-EM/QM-EX/QM-TS/IM-EM/IM-EX/IM-TS)"
} > $U/result_cast.log 2>&1
echo "全部完成 $(date +%m-%d_%H:%M)" >> $U/deploy_cast.log
