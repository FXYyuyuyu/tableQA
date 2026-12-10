#!/bin/bash
# e220:CoSQL dev 完整部署栈(路由通道置空)——e170 / T1 / e215 三个池,另做 T1 vs e170、e215 vs T1 的配对比较
cd /data/fxy/workspace/text2sql-multiturn-GPT
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python
E=src/experiments/e220_cosql
OUT=/tmp/claude-1008/-data-fxy-workspace-text2sql-multiturn-GPT/a298f15e-510b-4d56-90af-0f2b87b1e008/scratchpad/e112
P170="0=e220c_e055fp,1=e220c_plan2,2=e220c_edit,3=e220c_e170,4=e220c_e005,5=e220c_e007,6=e220c_chainrw,7=e220c_compedit"
PT1="0=e220c_e055fp,1=e220c_plan2,2=e220c_edit,3=e220c_e170,4=e220c_e005,5=e220c_a7,6=e220c_chainrw,7=e220c_compedit"
P215="0=e220c_e055fp_lesson,1=e220c_plan2,2=e220c_edit,3=e220c_e170,4=e220c_e005,5=e220c_a7,6=e220c_chainrw,7=e220c_compedit"
export DS=cosql CACHE=$E/cache_cosql.jsonl PYTHONPATH=src:. ROUTE_SRC=det
run() { TAG=$1 $PY src/experiments/e140_deterministic_route/multiswap_det.py --channel-json $E/chan_eval_cosql.json --x "$2" --y "$3" 2>&1 | grep -v "Warning\|it/s\]" | tail -12; }
echo "=== T1 vs e170 $(date +%T)"; run e220cT1 "$PT1" "$P170"
cp $OUT/pred_e220cT1_X.sql $E/out/pred_cosql_T1.sql; cp $OUT/pred_e220cT1_Y.sql $E/out/pred_cosql_e170.sql
echo "=== e215 vs T1 $(date +%T)"; run e220c215 "$P215" "$PT1"
cp $OUT/pred_e220c215_X.sql $E/out/pred_cosql_e215.sql
echo "=== e215 vs e170(配对)"
$PY src/experiments/e160_shape_values/compare_h1.py $E/out/pred_cosql_e170.sql $E/out/pred_cosql_e215.sql e220c215v170 2>&1 | grep -v "Warning\|it/s\]" | head -8
$PY src/experiments/e182_e170_a7/im_boot.py $E/out/pred_cosql_e170.sql $E/out/pred_cosql_e215.sql e215v170 2>&1 | tail -2
echo "=== 全部完成 $(date +%T)"
