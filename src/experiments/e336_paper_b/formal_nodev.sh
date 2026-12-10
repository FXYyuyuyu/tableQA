#!/bin/bash
# e334 通用正式栈:formal.sh <标签> <sparc|cosql> <8 个运行名,逗号> <路由 none|det> [去掉的槽] [对照 pred]
# 栈 = multiswap_det(R1/R2/R4、投票、空结果回退)→ deploy_any(e286 稳健子簇写法多数)→ em_rewrite_abl(W 改写 + W13 + H1b);U/IX/NOJ2/UNCAST/NOR4PREF。
source /data/fxy/workspace/text2sql-multiturn-GPT/src/experiments/e316_paper_runs/lib.sh
D=src/experiments/e334_witness_chain; T=$1; DSN=$2; R=$3; RT=$4; DR=$5; BASE=$6
export NOR4PREF=1   # e336:关闭依据 dev 错例加入的选择规则(UNCAST、UGROUND、NOJ2、IXPREF)
if [ $DSN = cosql ]; then export DS=cosql CACHE=src/experiments/e220_cosql/cache_cosql.jsonl; J=$E/chan_eval_cosql_r2p.json; RP=$E/empty_route.jsonl
else J=$CJ; RP=$([ $RT = det ] && echo src/runs/e140_route_det/traces.jsonl || echo $E/empty_route.jsonl); fi
XX=$(echo "$R" | tr ',' '\n' | awk -v d="$DR" '{printf "%s%d=%s", (NR>1?",":""), NR-1, (d != "" && NR-1 == d) ? "NONE" : $0}')
( exec 9>/data/fxy/.chan_eval.lock; flock 9; mkdir -p $OUT
  for r in $(echo "$R" | tr ',' '\n'); do
    python3 -c "import json,sys; sys.exit(0 if '$r' in json.load(open('$J')) else 1)" || CHAN_OUT=$J $PY src/experiments/reserve_pool/chan_eval.py src/runs/$r > /dev/null 2>&1
  done
  ROUTE_SRC=$([ $DSN = cosql ] && echo det || echo $RT) TAG=$T $PY src/experiments/e140_deterministic_route/multiswap_det.py --channel-json $J --x "$XX" > $D/stack_$T.log 2>&1
  cp $OUT/pred_${T}_X.sql $D/pred_${T}_S.sql )
env ${DR:+DROP=$DR} ROUTE_PATH=$RP RUNS=$R CACHE_TAG=$T XPRED=$D/pred_${T}_S.sql OUTPRED=$D/pred_${T}_X.sql $PY $E/deploy_any.py 2>&1 | grep -v -i "warn\|AST v" > $D/deploy_$T.log
env INPRED=$D/pred_${T}_X.sql $EQ W13=1 $PY $E/em_rewrite_abl.py dev $D/pred_${T}_em.sql > /dev/null 2>&1
B=${BASE:-$([ $DSN = cosql ] && echo src/experiments/e329_select_audit/pred_e329cr_em.sql || echo src/experiments/e329_select_audit/pred_e329sr_em.sql)}
{ echo "######## $DSN $T(路由 $RT,去槽 ${DR:-无};对 $B)"; cmp6 $B $D/pred_${T}_em.sql $T; imb $B $D/pred_${T}_em.sql "$T"; } > $D/result_$T.log 2>&1
echo "完成 $T $(date +%m-%d_%H:%M)" >> $D/formal.log
