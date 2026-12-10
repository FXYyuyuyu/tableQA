#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
D=src/experiments/e190_a7_feedback
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python
OUT=/tmp/claude-1008/-data-fxy-workspace-text2sql-multiturn-GPT/a298f15e-510b-4d56-90af-0f2b87b1e008/scratchpad/e112
mkdir -p $OUT $D/out
Y="0=e139_e055fp,1=e139_plan2,2=e139_edit,3=e170d_shapefirst_vhfollow,4=e139_e005,5=e139_e007,6=e142_chainrw_bankv2,7=e137_bi_compedit"
X="0=e139_e055fp,1=e139_plan2,2=e179d_opfirst_a7,3=e170d_shapefirst_vhfollow,4=e139_e005,5=e139_e007,6=e142_chainrw_bankv2,7=e137_bi_compedit"
ROUTE_SRC=det TAG=e190edit PYTHONPATH=src:. $PY src/experiments/e140_deterministic_route/multiswap_det.py --channel-json src/experiments/reserve_pool/chan_eval.json --x "$X" --y "$Y" 2>&1 | grep "池 X" | head -1
cp $OUT/pred_e190edit_X.sql $OUT/pred_e190edit_Y.sql $D/out/
echo "--- 对 e170"; PYTHONPATH=src:. $PY src/experiments/e160_shape_values/compare_h1.py $OUT/pred_e190edit_Y.sql $OUT/pred_e190edit_X.sql e190edit 2>&1 | grep -v "Warning\|it/s\]"
$PY src/experiments/e182_e170_a7/im_boot.py $OUT/pred_e190edit_Y.sql $OUT/pred_e190edit_X.sql "A7替换编辑式 vs e170" 2>&1 | grep -v -i warn
echo "--- 对 e170+A7 替换 e055(e182)"; PYTHONPATH=src:. $PY src/experiments/e160_shape_values/compare_h1.py src/experiments/e182_e170_a7/out/pred_e182rep_X.sql $OUT/pred_e190edit_X.sql e190vs182 2>&1 | grep -v "Warning\|it/s\]" | tail -4
echo "=== 全部完成"
