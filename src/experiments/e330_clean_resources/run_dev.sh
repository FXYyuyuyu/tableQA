#!/bin/bash
# e330 dev 一次确认(用户 10-31 同意):槽 0 经验库换成干净库 bank_conv_clean(只习惯类，去机械脏条目)→ 槽 0 独立重跑 → 同步重放(SParC = e313b 设置;CoSQL = e320 sql 设置)→ 正式部署栈(+NOR4PREF)
# 对照 = e329 r 变体(现役 + NOR4PREF,数字与现役相同)。
source /data/fxy/workspace/text2sql-multiturn-GPT/src/experiments/e316_paper_runs/lib.sh
V=src/experiments/e330_clean_resources; L=$V/run_dev.log; S=src/experiments/e237_sync_consensus/sync_consensus.py
U=src/experiments/e326_cosql_train_mirror; W=src/experiments/e329_select_audit; C=src/experiments/e220_cosql; CJC=$E/chan_eval_cosql_r2p.json
echo "开始 $(date +%m-%d_%H:%M)" >> $L
( $PY -m mtsql --config $V/cfg/dev/sparc_lessonclean.yaml > $V/gen_dev_sparc.log 2>&1; echo "槽0 SParC $(wc -l < src/runs/e330d_lessonclean/traces.jsonl) $(date +%m-%d_%H:%M)" >> $L
  $PY $S dev --mode replace --tag e330ds --min_votes 5 --pool_replace 0=e330d_lessonclean,7=e312d_p7 > $V/sync_dev_sparc.log 2>&1; echo "同步 SParC $(date +%m-%d_%H:%M)" >> $L ) &
CN="0=e330dc_lessonclean,1=e316c_plan2,2=e316c_edit,3=e316c_e170fix,4=e316c_e005,5=e318c_a7ng,6=e316c_chainrw,7=e316c_compedit"
( $PY -m mtsql --config $V/cfg/dev/cosql_lessonclean.yaml > $V/gen_dev_cosql.log 2>&1; echo "槽0 CoSQL $(wc -l < src/runs/e330dc_lessonclean/traces.jsonl) $(date +%m-%d_%H:%M)" >> $L
  $PY $S dev --mode replace --min_votes 5 --withhold_theta 2 --withhold_mode sql --tag e330cs --pool_replace "$CN" > $V/sync_dev_cosql.log 2>&1; echo "同步 CoSQL $(date +%m-%d_%H:%M)" >> $L ) &
wait
export UNCAST=1 UGROUND=1 NOJ2=1 IXPREF=1 NOR4PREF=1        # 选择栈开关只作用于部署(生成与同步同 e313b / e320)
RS2=$(echo $RN | sed 's/e215d_e055fp_lessonfirst/e330d_lessonclean/' | tr ',' '\n' | sed 's/^/e330ds_/' | paste -sd,)
deploy e330ds "$RS2" det; cp $E/pred_e330ds_em.sql $V/
R=$(echo e330dc_lessonclean,e316c_plan2,e316c_edit,e316c_e170fix,e316c_e005,e318c_a7ng,e316c_chainrw,e316c_compedit | tr ',' '\n' | sed 's/^/e330cs_/' | paste -sd,)
XX=$(echo "$R" | tr ',' '\n' | awk '{printf "%s%d=%s", (NR>1?",":""), NR-1, $0}')
( export DS=cosql CACHE=$C/cache_cosql.jsonl
  ( exec 9>/data/fxy/.chan_eval.lock; flock 9; mkdir -p $OUT
    for r in $(echo "$R" | tr ',' '\n'); do
      python3 -c "import json,sys; sys.exit(0 if '$r' in json.load(open('$CJC')) else 1)" || CHAN_OUT=$CJC $PY src/experiments/reserve_pool/chan_eval.py src/runs/$r > /dev/null 2>&1
    done
    ROUTE_SRC=det TAG=e330dc $PY src/experiments/e140_deterministic_route/multiswap_det.py --channel-json $CJC --x "$XX" > $V/stack_e330dc.log 2>&1
    cp $OUT/pred_e330dc_X.sql $V/pred_e330dc_S.sql )
  ROUTE_PATH=$E/empty_route.jsonl RUNS=$R CACHE_TAG=e330dc XPRED=$V/pred_e330dc_S.sql OUTPRED=$V/pred_e330dc_X.sql $PY $E/deploy_any.py 2>&1 | grep -v -i "warn\|AST v" > $V/deploy_e330dc.log
  env INPRED=$V/pred_e330dc_X.sql $EQ W13=1 $PY $E/em_rewrite_abl.py dev $V/pred_e330dc_em.sql > /dev/null 2>&1 )
{ echo "######## SParC 干净经验库(对 e329sr = 现役 + NOR4PREF)"; cmp6 $W/pred_e329sr_em.sql $V/pred_e330ds_em.sql s330; imb $W/pred_e329sr_em.sql $V/pred_e330ds_em.sql "SParC 干净经验库"
  ( export DS=cosql CACHE=$C/cache_cosql.jsonl
    echo "######## CoSQL 干净经验库(对 e329cr)"; cmp6 $W/pred_e329cr_em.sql $V/pred_e330dc_em.sql c330; imb $W/pred_e329cr_em.sql $V/pred_e330dc_em.sql "CoSQL 干净经验库" )
  echo "Rose-SQL 8B SParC 65.75/78.72/72.73/50.00/62.56/55.21;CoSQL 63.16/74.48/68.62/36.18/50.85/41.30(QM-EM/QM-EX/QM-TS/IM-EM/IM-EX/IM-TS)"
} > $V/result_dev.log 2>&1
echo "全部完成 $(date +%m-%d_%H:%M)" >> $L
