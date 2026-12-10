#!/bin/bash
# e319 评估。A:CoSQL 资源(CoSQL train 建)对 SParC 资源(冻结);B:去 A7 门控后同步能否吃掉门控收益(SParC dev / train / CoSQL 四格)。
source /data/fxy/workspace/text2sql-multiturn-GPT/src/experiments/e316_paper_runs/lib.sh
X=src/experiments/e319_cosql_resources; C=src/experiments/e220_cosql; CJC=$E/chan_eval_cosql_r2p.json
cdeploy() {
  local T=$1 R=$2
  local XX=$(echo "$R" | tr ',' '\n' | awk '{printf "%s%d=%s", (NR>1?",":""), NR-1, $0}')
  ( exec 9>/data/fxy/.chan_eval.lock; flock 9
    for r in $(echo "$R" | tr ',' '\n'); do
      { [ -f $CJC ] && python3 -c "import json,sys; sys.exit(0 if '$r' in json.load(open('$CJC')) else 1)"; } || CHAN_OUT=$CJC $PY src/experiments/reserve_pool/chan_eval.py src/runs/$r > /dev/null 2>&1
    done
    mkdir -p $OUT
    ROUTE_SRC=det TAG=$T $PY src/experiments/e140_deterministic_route/multiswap_det.py --channel-json $CJC --x "$XX" > $X/stack_$T.log 2>&1
    cp $OUT/pred_${T}_X.sql $X/pred_${T}_S.sql )
  ROUTE_PATH=$E/empty_route.jsonl RUNS=$R CACHE_TAG=$T XPRED=$X/pred_${T}_S.sql OUTPRED=$X/pred_${T}_X.sql $PY $E/deploy_any.py 2>&1 | grep -v -i "warn\|AST v" > $X/deploy_$T.log
  env INPRED=$X/pred_${T}_X.sql $EQ W13=1 $PY $E/em_rewrite_abl.py dev $X/pred_${T}_em.sql > /dev/null 2>&1
}
pre() { echo "$2" | tr ',' '\n' | sed "s/^/$1_/" | paste -sd,; }

# ===== A:CoSQL 资源 =====
P1N=e319c_e055fp_lesson,e316c_plan2,e316c_edit,e316c_e170fix,e316c_e005,e319c_a7,e319c_chainrw,e316c_compedit
P2N=e319c_e055fp_lesson,e318c_plan1,e316c_edit,e316c_e170fix,e316c_e005,e319c_a7ng,e319c_chainrw,e316c_compedit
CNG=e316c_e055fp_lesson,e316c_plan2,e316c_edit,e316c_e170fix,e316c_e005,e318c_a7ng,e316c_chainrw,e316c_compedit
( export DS=cosql CACHE=$C/cache_cosql.jsonl
  cdeploy e319cpn1 "$P1N"; cdeploy e319cps1 "$(pre e319cs1 $P1N)"
  cdeploy e319cpn2 "$P2N"; cdeploy e319cps2 "$(pre e319cs2 $P2N)"
  cdeploy e319cnng "$CNG"; cdeploy e319csng "$(pre e319cs_ng $CNG)"
  FZ=$E/pred_e316cfz_em.sql; FN=$E/pred_e316cns_em.sql
  { echo "######## A. CoSQL 资源(CoSQL train 建)对 SParC 资源(冻结 CoSQL 池);其余槽不变"
    echo "=== 同步:CoSQL 资源 对 冻结(A = 冻结)"; cmp6 $FZ $X/pred_e319cps1_em.sql c1s; imb $FZ $X/pred_e319cps1_em.sql "CoSQL 资源 vs 冻结(同步)"
    echo "=== 不同步:CoSQL 资源 对 冻结"; cmp6 $FN $X/pred_e319cpn1_em.sql c1n; imb $FN $X/pred_e319cpn1_em.sql "CoSQL 资源 vs 冻结(不同步)"
    echo "=== 候选终版(CoSQL 资源 + plan 一次调用 + 去 A7 门控)同步 对 冻结"; cmp6 $FZ $X/pred_e319cps2_em.sql c2s; imb $FZ $X/pred_e319cps2_em.sql "终版候选 vs 冻结"
    echo "=== 候选终版 对 纯范式(同步)"; cmp6 $E/pred_e316cps_em.sql $X/pred_e319cps2_em.sql c2p
    echo "=== 候选终版 同步 对 不同步"; cmp6 $X/pred_e319cpn2_em.sql $X/pred_e319cps2_em.sql c2c2; imb $X/pred_e319cpn2_em.sql $X/pred_e319cps2_em.sql "终版候选 同步 vs 不同步"
    for p in e319cps1 e319cpn1 e319cps2 e319cpn2; do $PY $E/strata.py $X/pred_${p}_em.sql "CoSQL $p" $C/cache_cosql.jsonl 41.30 68.62 2>&1 | grep -v -i warn; done
    echo "Rose-SQL 8B CoSQL:QM-EM 63.16 / QM-TS 68.62 / QM-EX 74.48 / IM-EM 36.18 / IM-TS 41.30 / IM-EX 50.85"
  } > $X/result_A_cosql.log 2>&1
  { echo "######## B(CoSQL). 去 A7 门控后同步能否吃掉门控收益 —— A = 不同步·带门控(冻结)"
    echo "=== 同步·带门控(冻结)"; cmp6 $FN $FZ cb1
    echo "=== 不同步·去门控"; cmp6 $FN $X/pred_e319cnng_em.sql cb2
    echo "=== 同步·去门控"; cmp6 $FN $X/pred_e319csng_em.sql cb3; imb $FN $X/pred_e319csng_em.sql "同步去门控 vs 不同步带门控"
  } > $X/result_B_cosql.log 2>&1 )

# ===== B(SParC dev):四格,正式栈含路由 =====
DNG=e316r_e215d_e055fp_lessonfirst,e316r_e139_plan2,e316r_e139_edit,e316r_e224d_e170_fix,e316r_e139_e005,e313d_p5,e316r_e142_chainrw_bankv2,e312d_p7
deploy e319dnng "$DNG" det; deploy e319dsng "$(pre e319ds_ng $DNG)" det
for p in e319dnng e319dsng; do cp $E/pred_${p}_em.sql $X/; done
RN_=$E/pred_e316rbn_em.sql
{ echo "######## B(SParC dev). A = 不同步·带门控(重建)"
  echo "=== 同步·带门控(重建)"; cmp6 $RN_ $E/pred_e316rbs_em.sql db1
  echo "=== 不同步·去门控"; cmp6 $RN_ $X/pred_e319dnng_em.sql db2
  echo "=== 同步·去门控"; cmp6 $RN_ $X/pred_e319dsng_em.sql db3; imb $RN_ $X/pred_e319dsng_em.sql "同步去门控 vs 不同步带门控"
} > $X/result_B_dev.log 2>&1
$PY $X/eval_train.py > $X/result_B_train.log 2>&1
$PY $X/eval_single.py > $X/result_single.log 2>&1
