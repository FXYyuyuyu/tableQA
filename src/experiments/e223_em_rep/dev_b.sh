#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
E=src/experiments/e223_em_rep; mkdir -p $E/out
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python
OUT=/tmp/claude-1008/-data-fxy-workspace-text2sql-multiturn-GPT/a298f15e-510b-4d56-90af-0f2b87b1e008/scratchpad/e112
export PYTHONPATH=src:.
Y="0=e139_e055fp,1=e139_plan2,2=e139_edit,3=e170d_shapefirst_vhfollow,4=e139_e005,5=e139_e007,6=e142_chainrw_bankv2,7=e137_bi_compedit"
X="0=e215d_e055fp_lessonfirst,1=e139_plan2,2=e139_edit,3=e170d_shapefirst_vhfollow,4=e139_e005,5=e179d_opfirst_a7,6=e142_chainrw_bankv2,7=e137_bi_compedit"
B=src/experiments/e215_lesson_first/out/pred_e215_X.sql
EMREP=$E/model.json EMFUZZ=1 ROUTE_SRC=det TAG=e223b $PY src/experiments/e140_deterministic_route/multiswap_det.py --channel-json src/experiments/reserve_pool/chan_eval.json --x "$X" --y "$Y" > $E/stack_b.log 2>&1
cp $OUT/pred_e223b_X.sql $E/out/
echo "--- e215 + EM 导向代表 对 e215"
$PY src/experiments/e160_shape_values/compare_h1.py $B $E/out/pred_e223b_X.sql e223b 2>&1 | grep -v "Warning\|it/s\]"
$PY src/experiments/e182_e170_a7/im_boot.py $B $E/out/pred_e223b_X.sql "e223b vs e215" 2>&1 | grep -v -i warn
echo "=== 完成"
