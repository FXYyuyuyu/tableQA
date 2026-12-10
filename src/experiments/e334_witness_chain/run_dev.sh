#!/bin/bash
# e334 dev 入池(用户 11-01):witness 在 CoSQL dev 独立生成(两半)→ 合并 → 现役 e320 统一共识(sql)同步，槽 7 compedit 换 witness(train 换槽最好)→ 正式栈(U/IX/NOJ2/UNCAST/NOR4PREF)→ 对 e329cr 现役。
source /data/fxy/workspace/text2sql-multiturn-GPT/src/experiments/e316_paper_runs/lib.sh
D=src/experiments/e334_witness_chain; L=$D/run_dev.log; C=src/experiments/e220_cosql; CJC=$E/chan_eval_cosql_r2p.json
SY=src/experiments/e237_sync_consensus/sync_consensus.py; W=${W:-e334c_witness}; K=${K:-7}; T=${T:-e334cw7}
echo "开始 $W 槽$K $T $(date +%m-%d_%H:%M)" >> $L
if [ ! -s src/runs/$W/traces.jsonl ]; then
  for h in a b; do ( $PY -m mtsql --config $D/cfg/${CFG:-witness_dev}_$h.yaml > $D/gen_dev_$h.log 2>&1; echo "生成完成 $h $(date +%m-%d_%H:%M)" >> $L ) & done; wait
  $PY $D/merge.py e316c_compedit $W ${W}_a ${W}_b >> $L 2>&1 || exit 1
fi
CNG="0=e316c_e055fp_lesson,1=e316c_plan2,2=e316c_edit,3=e316c_e170fix,4=e316c_e005,5=e318c_a7ng,6=e316c_chainrw,7=e316c_compedit"
CNG=$(echo $CNG | sed "s/$K=[^,]*/$K=$W/")
$PY $SY dev --mode replace --min_votes 5 --withhold_theta 2 --withhold_mode sql --tag $T --pool_replace "$CNG" > $D/sync_$T.log 2>&1
echo "同步完成 $(grep -c . src/runs/${T}_$W/traces.jsonl) $(date +%m-%d_%H:%M)" >> $L
export UNCAST=1 UGROUND=1 NOJ2=1 IXPREF=1 NOR4PREF=1 DS=cosql CACHE=$C/cache_cosql.jsonl
R=$(echo $CNG | tr ',' '\n' | sed "s/^[0-9]=/${T}_/" | paste -sd,)
XX=$(echo "$R" | tr ',' '\n' | awk '{printf "%s%d=%s", (NR>1?",":""), NR-1, $0}')
( exec 9>/data/fxy/.chan_eval.lock; flock 9; mkdir -p $OUT
  for r in $(echo "$R" | tr ',' '\n'); do
    python3 -c "import json,sys; sys.exit(0 if '$r' in json.load(open('$CJC')) else 1)" || CHAN_OUT=$CJC $PY src/experiments/reserve_pool/chan_eval.py src/runs/$r > /dev/null 2>&1
  done
  ROUTE_SRC=det TAG=$T $PY src/experiments/e140_deterministic_route/multiswap_det.py --channel-json $CJC --x "$XX" > $D/stack_$T.log 2>&1
  cp $OUT/pred_${T}_X.sql $D/pred_${T}_S.sql )
ROUTE_PATH=$E/empty_route.jsonl RUNS=$R CACHE_TAG=$T XPRED=$D/pred_${T}_S.sql OUTPRED=$D/pred_${T}_X.sql $PY $E/deploy_any.py 2>&1 | grep -v -i "warn\|AST v" > $D/deploy_$T.log
env INPRED=$D/pred_${T}_X.sql $EQ W13=1 $PY $E/em_rewrite_abl.py dev $D/pred_${T}_em.sql > /dev/null 2>&1
{ echo "######## CoSQL dev:$W 入槽 $K(对现役 e329cr)"; cmp6 src/experiments/e329_select_audit/pred_e329cr_em.sql $D/pred_${T}_em.sql $T
  imb src/experiments/e329_select_audit/pred_e329cr_em.sql $D/pred_${T}_em.sql "$W 槽$K"
  echo "Rose-SQL 8B CoSQL 63.16/74.48/68.62/36.18/50.85/41.30(QM-EM/QM-EX/QM-TS/IM-EM/IM-EX/IM-TS)"; } > $D/result_$T.log 2>&1
echo "全部完成 $T $(date +%m-%d_%H:%M)" >> $L
