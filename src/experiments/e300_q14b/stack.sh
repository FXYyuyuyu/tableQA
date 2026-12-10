#!/bin/bash
# e300:Qwen3-14B 已有同步共识池(e256 q14bs5_*)上套用现役完整栈:R2_PREC 部署栈(路由 = 已有 q14b_route)→ e286 写法多数代表 → EM6 + H1b,对 8B e286 与 Rose 原论文
cd /data/fxy/workspace/text2sql-multiturn-GPT
E=src/experiments/e300_q14b; PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python; export PYTHONPATH=src:.
export R2_PREC=1; CJ=src/experiments/e268_value_audit/chan_eval_r2p.json
OUT=/tmp/claude-1008/-data-fxy-workspace-text2sql-multiturn-GPT/a298f15e-510b-4d56-90af-0f2b87b1e008/scratchpad/e112; mkdir -p $OUT
M=${M:-q14b}; RT=${RT:-src/runs/q14b_route/traces.jsonl}; T=${T:-e300}
CH=(e215d_e055fp_lessonfirst e139_plan2 e139_edit e224d_e170_fix e139_e005 e179d_opfirst_a7 e142_chainrw_bankv2 e224d_compedit_fix)
X=""; R=""; for i in 0 1 2 3 4 5 6 7; do r=${M}s5_${M}_${CH[$i]}; X="$X,$i=$r"; R="$R,$r"
  python3 -c "import json,sys; sys.exit(0 if '$r' in json.load(open('$CJ')) else 1)" || CHAN_OUT=$CJ $PY src/experiments/reserve_pool/chan_eval.py src/runs/$r > /dev/null 2>&1; done
X=${X#,}; R=${R#,}
exec 9>/data/fxy/.chan_eval.lock; flock 9
ROUTE_SRC=det ROUTE_DET_PATH=$RT TAG=$T $PY src/experiments/e140_deterministic_route/multiswap_det.py --channel-json $CJ --x "$X" > $E/stack_$T.log 2>&1; cp $OUT/pred_${T}_X.sql $E/
flock -u 9
RUNS=$R ROUTE_PATH=$RT CACHE_TAG=$T XPRED=$E/pred_${T}_X.sql OUTPRED=$E/pred_${T}_e286_X.sql $PY src/experiments/e286_em_select/deploy.py 2>&1 | grep -v -i "warn\|AST v" > $E/deploy_$T.log
for p in "" _e286; do INPRED=$E/pred_${T}${p}_X.sql W4=1 W5=1 W5B=1 W6=1 $PY src/experiments/e242_first_em/em_rewrite.py dev $E/pred_${T}${p}_em6.sql > /dev/null 2>&1; done
B=src/experiments/e286_em_select/pred_e286_em6.sql
{ for p in "" _e286; do echo "=== $T$p(A = 8B e286)"; $PY src/experiments/e160_shape_values/compare_h1.py $B $E/pred_${T}${p}_em6.sql $T$p 2>&1 | grep -v "Warning\|it/s" | head -4; done; } > $E/result_$T.log
echo "=== 完成 $(date +%H:%M)" >> $E/result_$T.log
