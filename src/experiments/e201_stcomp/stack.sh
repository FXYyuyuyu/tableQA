#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
D=src/experiments/e201_stcomp
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python
OUT=/tmp/claude-1008/-data-fxy-workspace-text2sql-multiturn-GPT/a298f15e-510b-4d56-90af-0f2b87b1e008/scratchpad/e112
mkdir -p $OUT $D/out
until grep -q "全部完成" $D/run_dev.log; do sleep 60; done
cp src/experiments/reserve_pool/chan_eval.json src/experiments/reserve_pool/chan_eval.json.bak_e201
echo "=== 通道评测 e201d_stcomp"
PYTHONPATH=src:. $PY src/experiments/reserve_pool/chan_eval.py src/runs/e201d_stcomp 2>&1 | grep -v Warning | grep "全量\|首轮 \|追问轮"
Y="0=e139_e055fp,1=e139_plan2,2=e139_edit,3=e170d_shapefirst_vhfollow,4=e139_e005,5=e139_e007,6=e142_chainrw_bankv2,7=e137_bi_compedit"
X="0=e139_e055fp,1=e139_plan2,2=e139_edit,3=e170d_shapefirst_vhfollow,4=e139_e005,5=e179d_opfirst_a7,6=e142_chainrw_bankv2,7=e137_bi_compedit,8=e201d_stcomp"
echo "=== $(date +%H:%M:%S) T1 + 状态编译第 9 条"
ROUTE_SRC=det TAG=e201t1sc PYTHONPATH=src:. $PY src/experiments/e140_deterministic_route/multiswap_det.py --channel-json src/experiments/reserve_pool/chan_eval.json --x "$X" --y "$Y" 2>&1 | grep "池 X" | head -1
cp $OUT/pred_e201t1sc_X.sql $OUT/pred_e201t1sc_Y.sql $D/out/
echo "--- 对 e170"; PYTHONPATH=src:. $PY src/experiments/e160_shape_values/compare_h1.py $D/out/pred_e201t1sc_Y.sql $D/out/pred_e201t1sc_X.sql e201a 2>&1 | grep -v "Warning\|it/s\]"
$PY src/experiments/e182_e170_a7/im_boot.py $D/out/pred_e201t1sc_Y.sql $D/out/pred_e201t1sc_X.sql "T1+SC vs e170" 2>&1 | grep -v -i warn
echo "--- 对 T1(e197t1)"; PYTHONPATH=src:. $PY src/experiments/e160_shape_values/compare_h1.py src/experiments/e197_style_chains/out/pred_e197t1_X.sql $D/out/pred_e201t1sc_X.sql e201b 2>&1 | grep -v "Warning\|it/s\]" | tail -4
$PY src/experiments/e182_e170_a7/im_boot.py src/experiments/e197_style_chains/out/pred_e197t1_X.sql $D/out/pred_e201t1sc_X.sql "T1+SC vs T1" 2>&1 | grep -v -i warn
echo "=== 全部完成"
