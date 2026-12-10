#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python
X="0=e139_e055fp,1=e139_plan2,2=e139_edit,3=e138a_full_hist,4=e139_e005,5=e139_e007,6=e142_chainrw_bankv2,7=e137_bi_compedit"
echo "=== $(date +%H:%M:%S) 完整栈:X=现役 vs XS=现役+形状改选(m=3, δ=0.5)"
ROUTE_SRC=det TAG=e162 PYTHONPATH=src:. $PY src/experiments/e162_shape_select/deploy_shape.py --channel-json src/experiments/reserve_pool/chan_eval.json --x "$X" 2>&1 | grep -v "Warning\|it/s\]" | sed -n '/=== 官方六指标/,/=== 首轮/p'
echo "=== $(date +%H:%M:%S) 两边叠加 H1b"
OUT=/tmp/claude-1008/-data-fxy-workspace-text2sql-multiturn-GPT/a298f15e-510b-4d56-90af-0f2b87b1e008/scratchpad/e112
PYTHONPATH=src:. $PY src/experiments/e160_shape_values/compare_h1.py $OUT/pred_e162_X.sql $OUT/pred_e162_XS.sql e162 2>&1 | grep -v "Warning\|it/s\]"
echo "=== 完成 $(date +%H:%M:%S)"
