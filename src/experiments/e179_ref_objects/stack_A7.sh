#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
D=src/experiments/e179_ref_objects
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python
OUT=/tmp/claude-1008/-data-fxy-workspace-text2sql-multiturn-GPT/a298f15e-510b-4d56-90af-0f2b87b1e008/scratchpad/e112
mkdir -p $OUT $D/out
Y="0=e139_e055fp,1=e139_plan2,2=e139_edit,3=e138a_full_hist,4=e139_e005,5=e139_e007,6=e142_chainrw_bankv2,7=e137_bi_compedit"
run() {
  echo "=== $(date +%H:%M:%S) $1"
  ROUTE_SRC=det TAG=$1 PYTHONPATH=src:. $PY src/experiments/e140_deterministic_route/multiswap_det.py --channel-json src/experiments/reserve_pool/chan_eval.json --x "$2" --y "$Y" 2>&1 | grep -v "Warning\|it/s\]" | grep "池 X"
  cp $OUT/pred_$1_X.sql $D/out/ 2>/dev/null
  PYTHONPATH=src:. $PY src/experiments/e160_shape_values/compare_h1.py $OUT/pred_$1_Y.sql $OUT/pred_$1_X.sql $1 2>&1 | grep -v "Warning\|it/s\]"
}
run e179a7rep "0=e179d_opfirst_a7,1=e139_plan2,2=e139_edit,3=e138a_full_hist,4=e139_e005,5=e139_e007,6=e142_chainrw_bankv2,7=e137_bi_compedit"
run e179a7n9 "$Y,8=e179d_opfirst_a7"
echo "=== 全部完成 $(date +%H:%M:%S)"
