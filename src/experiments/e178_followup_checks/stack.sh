#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
D=src/experiments/e178_followup_checks
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python
OUT=/tmp/claude-1008/-data-fxy-workspace-text2sql-multiturn-GPT/a298f15e-510b-4d56-90af-0f2b87b1e008/scratchpad/e112
mkdir -p $D/out
Y="0=e139_e055fp,1=e139_plan2,2=e139_edit,3=e138a_full_hist,4=e139_e005,5=e139_e007,6=e142_chainrw_bankv2,7=e137_bi_compedit"
for v in a5 a5i; do
  X="0=e178d_opfirst_$v,1=e139_plan2,2=e139_edit,3=e138a_full_hist,4=e139_e005,5=e139_e007,6=e142_chainrw_bankv2,7=e137_bi_compedit"
  echo "=== $(date +%H:%M:%S) 完整部署栈 $v(替换槽 0 e055)"
  ROUTE_SRC=det TAG=e178$v PYTHONPATH=src:. $PY src/experiments/e140_deterministic_route/multiswap_det.py --channel-json src/experiments/reserve_pool/chan_eval.json --x "$X" --y "$Y" 2>&1 | grep -v "Warning\|it/s\]" | sed -n '/=== 官方六指标/,/=== 首轮/p' | grep -v "F′\|环境项\|总效应\|五个检索\|46/43"
  cp $OUT/pred_e178${v}_X.sql $D/out/
  PYTHONPATH=src:. $PY src/experiments/e160_shape_values/compare_h1.py $OUT/pred_e178${v}_Y.sql $OUT/pred_e178${v}_X.sql e178$v 2>&1 | grep -v "Warning\|it/s\]"
done
echo "=== 全部完成 $(date +%H:%M:%S)"
