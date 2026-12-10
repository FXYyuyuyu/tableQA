#!/bin/bash
# e320 评估:统一共识策略(full / sql)对 四格(不同步·带门控 = 基线、同步·带门控、不同步·去门控、同步·去门控;后两格来自 e319)
source /data/fxy/workspace/text2sql-multiturn-GPT/src/experiments/e316_paper_runs/lib.sh
U=src/experiments/e320_unified_consensus; X=src/experiments/e319_cosql_resources; C=src/experiments/e220_cosql; CJC=$E/chan_eval_cosql_r2p.json
cdeploy() {
  local T=$1 R=$2
  local XX=$(echo "$R" | tr ',' '\n' | awk '{printf "%s%d=%s", (NR>1?",":""), NR-1, $0}')
  ( exec 9>/data/fxy/.chan_eval.lock; flock 9
    for r in $(echo "$R" | tr ',' '\n'); do
      { [ -f $CJC ] && python3 -c "import json,sys; sys.exit(0 if '$r' in json.load(open('$CJC')) else 1)"; } || CHAN_OUT=$CJC $PY src/experiments/reserve_pool/chan_eval.py src/runs/$r > /dev/null 2>&1
    done
    mkdir -p $OUT
    ROUTE_SRC=det TAG=$T $PY src/experiments/e140_deterministic_route/multiswap_det.py --channel-json $CJC --x "$XX" > $U/stack_$T.log 2>&1
    cp $OUT/pred_${T}_X.sql $U/pred_${T}_S.sql )
  ROUTE_PATH=$E/empty_route.jsonl RUNS=$R CACHE_TAG=$T XPRED=$U/pred_${T}_S.sql OUTPRED=$U/pred_${T}_X.sql $PY $E/deploy_any.py 2>&1 | grep -v -i "warn\|AST v" > $U/deploy_$T.log
  env INPRED=$U/pred_${T}_X.sql $EQ W13=1 $PY $E/em_rewrite_abl.py dev $U/pred_${T}_em.sql > /dev/null 2>&1
}
pre() { echo "$2" | tr ',' '\n' | sed "s/^/$1_/" | paste -sd,; }
DNG=e316r_e215d_e055fp_lessonfirst,e316r_e139_plan2,e316r_e139_edit,e316r_e224d_e170_fix,e316r_e139_e005,e313d_p5,e316r_e142_chainrw_bankv2,e312d_p7
CNG=e316c_e055fp_lesson,e316c_plan2,e316c_edit,e316c_e170fix,e316c_e005,e318c_a7ng,e316c_chainrw,e316c_compedit
deploy e320dsf "$(pre e320ds_f $DNG)" det; deploy e320dss "$(pre e320ds_s $DNG)" det
for p in e320dsf e320dss; do cp $E/pred_${p}_em.sql $U/; done
RN_=$E/pred_e316rbn_em.sql
{ echo "######## SParC dev(正式栈含路由)。A = 不同步·带门控(重建)"
  echo "=== 同步·带门控"; cmp6 $RN_ $E/pred_e316rbs_em.sql d1
  echo "=== 不同步·去门控"; cmp6 $RN_ $X/pred_e319dnng_em.sql d2
  echo "=== 同步·去门控"; cmp6 $RN_ $X/pred_e319dsng_em.sql d3
  echo "=== 统一共识(撤全部答案)"; cmp6 $RN_ $U/pred_e320dsf_em.sql d4; imb $RN_ $U/pred_e320dsf_em.sql "统一 full vs 不同步带门控"
  echo "--- 统一 full 对 同步·带门控"; cmp6 $E/pred_e316rbs_em.sql $U/pred_e320dsf_em.sql d4b
  echo "=== 统一共识(只撤上一轮 SQL)"; cmp6 $RN_ $U/pred_e320dss_em.sql d5; imb $RN_ $U/pred_e320dss_em.sql "统一 sql vs 不同步带门控"
  echo "--- 统一 sql 对 同步·带门控"; cmp6 $E/pred_e316rbs_em.sql $U/pred_e320dss_em.sql d5b
} > $U/result_dev.log 2>&1
( export DS=cosql CACHE=$C/cache_cosql.jsonl
  cdeploy e320csf "$(pre e320cs_f $CNG)"; cdeploy e320css "$(pre e320cs_s $CNG)"
  FN=$E/pred_e316cns_em.sql; FZ=$E/pred_e316cfz_em.sql
  { echo "######## CoSQL。A = 不同步·带门控(冻结)"
    echo "=== 同步·带门控"; cmp6 $FN $FZ c1
    echo "=== 不同步·去门控"; cmp6 $FN $X/pred_e319cnng_em.sql c2
    echo "=== 同步·去门控"; cmp6 $FN $X/pred_e319csng_em.sql c3
    echo "=== 统一共识(撤全部答案)"; cmp6 $FN $U/pred_e320csf_em.sql c4; imb $FN $U/pred_e320csf_em.sql "统一 full vs 不同步带门控"
    echo "--- 统一 full 对 同步·带门控"; cmp6 $FZ $U/pred_e320csf_em.sql c4b
    echo "=== 统一共识(只撤上一轮 SQL)"; cmp6 $FN $U/pred_e320css_em.sql c5; imb $FN $U/pred_e320css_em.sql "统一 sql vs 不同步带门控"
    echo "--- 统一 sql 对 同步·带门控"; cmp6 $FZ $U/pred_e320css_em.sql c5b
  } > $U/result_cosql.log 2>&1 )
$PY $U/eval_train.py > $U/result_train.log 2>&1
$PY $U/fire.py > $U/fire.log 2>&1
