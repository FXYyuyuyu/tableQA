#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
D=src/experiments/e203_weighted_vote
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python
OUT=/tmp/claude-1008/-data-fxy-workspace-text2sql-multiturn-GPT/a298f15e-510b-4d56-90af-0f2b87b1e008/scratchpad/e112
mkdir -p $OUT $D/out
Y="0=e139_e055fp,1=e139_plan2,2=e139_edit,3=e170d_shapefirst_vhfollow,4=e139_e005,5=e139_e007,6=e142_chainrw_bankv2,7=e137_bi_compedit"
T1="0=e139_e055fp,1=e139_plan2,2=e139_edit,3=e170d_shapefirst_vhfollow,4=e139_e005,5=e179d_opfirst_a7,6=e142_chainrw_bankv2,7=e137_bi_compedit"
BT1=src/experiments/e197_style_chains/out/pred_e197t1_X.sql; B170=src/experiments/e197_style_chains/out/pred_e197t1_Y.sql
run() {
  echo "=== $(date +%H:%M:%S) $1  VOTE_W=$3"
  VOTE_W="$3" ROUTE_SRC=det TAG=$1 PYTHONPATH=src:. $PY src/experiments/e140_deterministic_route/multiswap_det.py --channel-json src/experiments/reserve_pool/chan_eval.json --x "$2" --y "$Y" 2>&1 | grep "池 X" | head -1
  cp $OUT/pred_$1_X.sql $D/out/
  echo "--- 对 T1"; PYTHONPATH=src:. $PY src/experiments/e160_shape_values/compare_h1.py $BT1 $D/out/pred_$1_X.sql $1a 2>&1 | grep -v "Warning\|it/s\]"
  $PY src/experiments/e182_e170_a7/im_boot.py $BT1 $D/out/pred_$1_X.sql "$1 vs T1" 2>&1 | grep -v -i warn
  echo "--- 对 e170"; PYTHONPATH=src:. $PY src/experiments/e160_shape_values/compare_h1.py $B170 $D/out/pred_$1_X.sql $1b 2>&1 | grep -v "Warning\|it/s\]" | tail -4
}
run e203reg "$T1" ""
run e203w4 "$T1,8=e201d_stcomp" "0:1.03,1:0.93,2:0.54,3:1.04,4:0.85,5:1.25,6:1.16,7:0.85,8:0.86"
run e203w3 "$T1,8=e201d_stcomp" "8:0.001"
echo "=== 全部完成"
