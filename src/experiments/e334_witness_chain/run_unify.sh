#!/bin/bash
# e334:SParC 统一部署(与 CoSQL e329cr 完全同配置)= e320 统一共识(sql)池 e320ds_s_*,无路由，deploy_any + em_rewrite_abl,UNCAST/UGROUND/NOJ2/IXPREF/NOR4PREF;对 e329sr(e313b 池 + 确定性路由)。
source /data/fxy/workspace/text2sql-multiturn-GPT/src/experiments/e316_paper_runs/lib.sh
D=src/experiments/e334_witness_chain; T=${T:-e334su}
export UNCAST=1 UGROUND=1 NOJ2=1 IXPREF=1 NOR4PREF=1
R=${R:-$(echo e316r_e215d_e055fp_lessonfirst,e316r_e139_plan2,e316r_e139_edit,e316r_e224d_e170_fix,e316r_e139_e005,e313d_p5,e316r_e142_chainrw_bankv2,e312d_p7 | tr ',' '\n' | sed 's/^/e320ds_s_/' | paste -sd,)}
XX=$(echo "$R" | tr ',' '\n' | awk '{printf "%s%d=%s", (NR>1?",":""), NR-1, $0}')
( exec 9>/data/fxy/.chan_eval.lock; flock 9; mkdir -p $OUT
  for r in $(echo "$R" | tr ',' '\n'); do
    python3 -c "import json,sys; sys.exit(0 if '$r' in json.load(open('$CJ')) else 1)" || CHAN_OUT=$CJ $PY src/experiments/reserve_pool/chan_eval.py src/runs/$r > /dev/null 2>&1
  done
  ROUTE_SRC=none TAG=$T $PY src/experiments/e140_deterministic_route/multiswap_det.py --channel-json $CJ --x "$XX" > $D/stack_$T.log 2>&1
  cp $OUT/pred_${T}_X.sql $D/pred_${T}_S.sql )
ROUTE_PATH=$E/empty_route.jsonl RUNS=$R CACHE_TAG=$T XPRED=$D/pred_${T}_S.sql OUTPRED=$D/pred_${T}_X.sql $PY $E/deploy_any.py 2>&1 | grep -v -i "warn\|AST v" > $D/deploy_$T.log
env INPRED=$D/pred_${T}_X.sql $EQ W13=1 $PY $E/em_rewrite_abl.py dev $D/pred_${T}_em.sql > /dev/null 2>&1
{ echo "######## SParC dev 统一配置 $T(对现役 e329sr)"; cmp6 src/experiments/e329_select_audit/pred_e329sr_em.sql $D/pred_${T}_em.sql $T
  imb src/experiments/e329_select_audit/pred_e329sr_em.sql $D/pred_${T}_em.sql "$T vs e329sr"
  echo "Rose-SQL 8B SParC 65.75/78.72/72.73/50.00/62.56/55.21(QM-EM/QM-EX/QM-TS/IM-EM/IM-EX/IM-TS)"; } > $D/result_$T.log 2>&1
echo "完成 $T $(date +%m-%d_%H:%M)" >> $D/run_unify.log
