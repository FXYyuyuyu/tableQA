#!/bin/bash
# e318 评估:SParC dev / CoSQL 正式栈(不剪枝;dev 另出无路由版)+ 按轮分层与区间;train 镜像复刻栈;三处单链 plan2 一次调用 vs 两次调用
source /data/fxy/workspace/text2sql-multiturn-GPT/src/experiments/e316_paper_runs/lib.sh
X=src/experiments/e318_plan1_nogate
NN=e312d_p0,e318d_plan1,e316r_e139_edit,e316r_e224d_e170_fix,e316r_e139_e005,e313d_p5,e316r_e142_chainrw_bankv2,e312d_p7
NS=$(echo $NN | tr ',' '\n' | sed 's/^/e318ds_/' | paste -sd,)
deploy e318dsy "$NS" det; deploy e318dsn "$NS" none; deploy e318dns "$NN" det
for p in e318dsy e318dsn e318dns; do cp $E/pred_${p}_em.sql $X/ 2>/dev/null; done
{ echo "=== SParC dev:新配置(同步·路由)对 重建冻结(同步·路由)(A = 重建)"; cmp6 $E/pred_e316rbs_em.sql $X/pred_e318dsy_em.sql d_new; imb $E/pred_e316rbs_em.sql $X/pred_e318dsy_em.sql "新 vs 重建冻结"
  echo "=== SParC dev:新配置(同步·无路由)对 重建冻结(同步·无路由)"; cmp6 $E/pred_e316rbsn_em.sql $X/pred_e318dsn_em.sql d_new_nr
  echo "=== SParC dev:新配置 同步 对 不同步(路由)"; cmp6 $X/pred_e318dns_em.sql $X/pred_e318dsy_em.sql d_c2; imb $X/pred_e318dns_em.sql $X/pred_e318dsy_em.sql "新配置 同步 vs 不同步"
  $PY $E/strata.py $X/pred_e318dsy_em.sql 'SParC 新配置(同步·路由)' src/experiments/e081_contrastive/cache.jsonl 55.21 72.73 2>&1 | grep -v -i warn
  echo "Rose-SQL 8B SParC:QM-EM 65.75 / QM-TS 72.73 / QM-EX 78.72 / IM-EM 50.00 / IM-TS 55.21 / IM-EX 62.56"
} > $X/result_dev.log 2>&1

# CoSQL(DS / CACHE;路由各键为空)
C=src/experiments/e220_cosql; CJC=$E/chan_eval_cosql_r2p.json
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
CN=e316c_p0,e318c_plan1,e316c_edit,e316c_e170fix,e316c_e005,e318c_a7ng,e316c_chainrw,e316c_compedit
CS=$(echo $CN | tr ',' '\n' | sed 's/^/e318cs_/' | paste -sd,)
( export DS=cosql CACHE=$C/cache_cosql.jsonl
  cdeploy e318csy "$CS"; cdeploy e318cns "$CN"
  { echo "=== CoSQL:新配置(同步)对 冻结(同步)(A = 冻结)"; cmp6 $E/pred_e316cfz_em.sql $X/pred_e318csy_em.sql c_new_fz; imb $E/pred_e316cfz_em.sql $X/pred_e318csy_em.sql "CoSQL 新 vs 冻结"
    echo "=== CoSQL:新配置(同步)对 纯范式(同步)(A = 纯范式)"; cmp6 $E/pred_e316cps_em.sql $X/pred_e318csy_em.sql c_new_pure; imb $E/pred_e316cps_em.sql $X/pred_e318csy_em.sql "CoSQL 新 vs 纯范式"
    echo "=== CoSQL:新配置 同步 对 不同步"; cmp6 $X/pred_e318cns_em.sql $X/pred_e318csy_em.sql c_c2; imb $X/pred_e318cns_em.sql $X/pred_e318csy_em.sql "CoSQL 新配置 同步 vs 不同步"
    $PY $E/strata.py $X/pred_e318csy_em.sql 'CoSQL 新配置(同步)' $C/cache_cosql.jsonl 41.30 68.62 2>&1 | grep -v -i warn
    $PY $E/strata.py $X/pred_e318cns_em.sql 'CoSQL 新配置(不同步)' $C/cache_cosql.jsonl 41.30 68.62 2>&1 | grep -v -i warn
    echo "Rose-SQL 8B CoSQL:QM-EM 63.16 / QM-TS 68.62 / QM-EX 74.48 / IM-EM 36.18 / IM-TS 41.30 / IM-EX 50.85"
  } > $X/result_cosql.log 2>&1 )
$PY $X/eval_rep.py > $X/result_rep.log 2>&1
