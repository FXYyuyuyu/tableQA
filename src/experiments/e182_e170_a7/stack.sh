#!/bin/bash
# e182:A7 叠加在 e170 部署(槽 3 = e170d_shapefirst_vhfollow)上;对照 e170 本身与现役 72.73
cd /data/fxy/workspace/text2sql-multiturn-GPT
D=src/experiments/e182_e170_a7
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python
OUT=/tmp/claude-1008/-data-fxy-workspace-text2sql-multiturn-GPT/a298f15e-510b-4d56-90af-0f2b87b1e008/scratchpad/e112
mkdir -p $OUT $D/out
Y="0=e139_e055fp,1=e139_plan2,2=e139_edit,3=e170d_shapefirst_vhfollow,4=e139_e005,5=e139_e007,6=e142_chainrw_bankv2,7=e137_bi_compedit"
run() {
  echo "=== $(date +%H:%M:%S) $1"
  ROUTE_SRC=det TAG=$1 PYTHONPATH=src:. $PY src/experiments/e140_deterministic_route/multiswap_det.py --channel-json src/experiments/reserve_pool/chan_eval.json --x "$2" --y "$Y" > /dev/null 2>&1
  cp $OUT/pred_$1_X.sql $OUT/pred_$1_Y.sql $D/out/ 2>/dev/null
  echo "--- 对 e170 部署"; PYTHONPATH=src:. $PY src/experiments/e160_shape_values/compare_h1.py $OUT/pred_$1_Y.sql $OUT/pred_$1_X.sql $1 2>&1 | grep -v "Warning\|it/s\]"
  echo "--- 对现役 72.73"; PYTHONPATH=src:. $PY src/experiments/e160_shape_values/compare_h1.py src/experiments/e160_shape_values/out/pred_e160_A.sql $OUT/pred_$1_X.sql $1c 2>&1 | grep -v "Warning\|it/s\]" | tail -4
}
run e182rep "0=e179d_opfirst_a7,1=e139_plan2,2=e139_edit,3=e170d_shapefirst_vhfollow,4=e139_e005,5=e139_e007,6=e142_chainrw_bankv2,7=e137_bi_compedit"
run e182n9 "$Y,8=e179d_opfirst_a7"
echo "=== 全部完成 $(date +%H:%M:%S)"
