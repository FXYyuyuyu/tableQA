#!/bin/bash
# 重启后续跑:T1 用已有预测补"对 e182";T2 完整跑
cd /data/fxy/workspace/text2sql-multiturn-GPT
D=src/experiments/e197_style_chains
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python
OUT=/tmp/claude-1008/-data-fxy-workspace-text2sql-multiturn-GPT/a298f15e-510b-4d56-90af-0f2b87b1e008/scratchpad/e112
mkdir -p $OUT $D/out
Y="0=e139_e055fp,1=e139_plan2,2=e139_edit,3=e170d_shapefirst_vhfollow,4=e139_e005,5=e139_e007,6=e142_chainrw_bankv2,7=e137_bi_compedit"
B=src/experiments/e182_e170_a7/out/pred_e182rep_X.sql
cmp182() {
  echo "--- $1 对 e182"; PYTHONPATH=src:. $PY src/experiments/e160_shape_values/compare_h1.py $B $D/out/pred_$1_X.sql $1b 2>&1 | grep -v "Warning\|it/s\]"
  $PY src/experiments/e182_e170_a7/im_boot.py $B $D/out/pred_$1_X.sql "$1 vs e182" 2>&1 | grep -v -i warn
}
echo "=== $(date +%H:%M:%S) e197t1(已有预测)"; cmp182 e197t1
echo "=== $(date +%H:%M:%S) e197t2"
ROUTE_SRC=det TAG=e197t2 PYTHONPATH=src:. $PY src/experiments/e140_deterministic_route/multiswap_det.py --channel-json src/experiments/reserve_pool/chan_eval.json --x "0=e179d_opfirst_a7,1=e139_plan2,2=e139_edit,3=e170d_shapefirst_vhfollow,4=e139_e005,5=e179d_opfirst_a6b,6=e142_chainrw_bankv2,7=e137_bi_compedit" --y "$Y" 2>&1 | grep "池 X" | head -1
cp $OUT/pred_e197t2_X.sql $OUT/pred_e197t2_Y.sql $D/out/
echo "--- e197t2 对 e170"; PYTHONPATH=src:. $PY src/experiments/e160_shape_values/compare_h1.py $D/out/pred_e197t2_Y.sql $D/out/pred_e197t2_X.sql e197t2 2>&1 | grep -v "Warning\|it/s\]"
$PY src/experiments/e182_e170_a7/im_boot.py $D/out/pred_e197t2_Y.sql $D/out/pred_e197t2_X.sql "e197t2 vs e170" 2>&1 | grep -v -i warn
cmp182 e197t2
echo "=== 全部完成"
