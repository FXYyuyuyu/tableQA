#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
D=src/experiments/e215_lesson_first
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python
OUT=/tmp/claude-1008/-data-fxy-workspace-text2sql-multiturn-GPT/a298f15e-510b-4d56-90af-0f2b87b1e008/scratchpad/e112
mkdir -p $OUT $D/out
PYTHONPATH=src:. $PY -m mtsql --config $D/dev.yaml > $D/run_dev.log 2>&1
cp src/experiments/reserve_pool/chan_eval.json src/experiments/reserve_pool/chan_eval.json.bak_e215
PYTHONPATH=src:. $PY src/experiments/reserve_pool/chan_eval.py src/runs/e215d_e055fp_lessonfirst 2>&1 | grep -v Warning | grep "全量\|首轮 \|追问轮"
Y="0=e139_e055fp,1=e139_plan2,2=e139_edit,3=e170d_shapefirst_vhfollow,4=e139_e005,5=e139_e007,6=e142_chainrw_bankv2,7=e137_bi_compedit"
X="0=e215d_e055fp_lessonfirst,1=e139_plan2,2=e139_edit,3=e170d_shapefirst_vhfollow,4=e139_e005,5=e179d_opfirst_a7,6=e142_chainrw_bankv2,7=e137_bi_compedit"
BT1=src/experiments/e197_style_chains/out/pred_e197t1_X.sql; B170=src/experiments/e197_style_chains/out/pred_e197t1_Y.sql
ROUTE_SRC=det TAG=e215 PYTHONPATH=src:. $PY src/experiments/e140_deterministic_route/multiswap_det.py --channel-json src/experiments/reserve_pool/chan_eval.json --x "$X" --y "$Y" 2>&1 | grep "池 X" | head -1
cp $OUT/pred_e215_X.sql $D/out/
echo "--- 对 T1"; PYTHONPATH=src:. $PY src/experiments/e160_shape_values/compare_h1.py $BT1 $D/out/pred_e215_X.sql e215a 2>&1 | grep -v "Warning\|it/s\]"
$PY src/experiments/e182_e170_a7/im_boot.py $BT1 $D/out/pred_e215_X.sql "e215 vs T1" 2>&1 | grep -v -i warn
echo "--- 对 e170"; PYTHONPATH=src:. $PY src/experiments/e160_shape_values/compare_h1.py $B170 $D/out/pred_e215_X.sql e215b 2>&1 | grep -v "Warning\|it/s\]" | tail -4
echo "=== 全部完成"
