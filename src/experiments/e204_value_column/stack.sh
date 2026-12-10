#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
D=src/experiments/e204_value_column
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python
OUT=/tmp/claude-1008/-data-fxy-workspace-text2sql-multiturn-GPT/a298f15e-510b-4d56-90af-0f2b87b1e008/scratchpad/e112
mkdir -p $OUT $D/out
until grep -q "全部完成" src/experiments/e203_weighted_vote/stack.log; do sleep 30; done
Y="0=e139_e055fp,1=e139_plan2,2=e139_edit,3=e170d_shapefirst_vhfollow,4=e139_e005,5=e139_e007,6=e142_chainrw_bankv2,7=e137_bi_compedit"
T1="0=e139_e055fp,1=e139_plan2,2=e139_edit,3=e170d_shapefirst_vhfollow,4=e139_e005,5=e179d_opfirst_a7,6=e142_chainrw_bankv2,7=e137_bi_compedit"
BT1=src/experiments/e197_style_chains/out/pred_e197t1_X.sql; B170=src/experiments/e197_style_chains/out/pred_e197t1_Y.sql
echo "=== $(date +%H:%M:%S) T1 + R5"
R5=1 ROUTE_SRC=det TAG=e204r5 PYTHONPATH=src:. $PY src/experiments/e140_deterministic_route/multiswap_det.py --channel-json src/experiments/reserve_pool/chan_eval.json --x "$T1" --y "$Y" 2>&1 | grep "池 X" | head -1
cp $OUT/pred_e204r5_X.sql $D/out/
echo "--- 对 T1"; PYTHONPATH=src:. $PY src/experiments/e160_shape_values/compare_h1.py $BT1 $D/out/pred_e204r5_X.sql e204a 2>&1 | grep -v "Warning\|it/s\]"
$PY src/experiments/e182_e170_a7/im_boot.py $BT1 $D/out/pred_e204r5_X.sql "T1+R5 vs T1" 2>&1 | grep -v -i warn
echo "--- 对 e170"; PYTHONPATH=src:. $PY src/experiments/e160_shape_values/compare_h1.py $B170 $D/out/pred_e204r5_X.sql e204b 2>&1 | grep -v "Warning\|it/s\]" | tail -4
echo "=== 全部完成"
