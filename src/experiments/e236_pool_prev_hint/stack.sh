#!/bin/bash
# 用法:stack.sh <TAG> <X 池规格>(对 e224sboth)
cd /data/fxy/workspace/text2sql-multiturn-GPT
exec 9>/data/fxy/.chan_eval.lock; flock 9
E=src/experiments/e236_pool_prev_hint
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python
OUT=/tmp/claude-1008/-data-fxy-workspace-text2sql-multiturn-GPT/a298f15e-510b-4d56-90af-0f2b87b1e008/scratchpad/e112; mkdir -p $OUT
export PYTHONPATH=src:.
for r in $(echo "$2" | tr ',' '\n' | cut -d= -f2); do python3 -c "import json,sys; sys.exit(0 if '$r' in json.load(open('src/experiments/reserve_pool/chan_eval.json')) else 1)" || $PY src/experiments/reserve_pool/chan_eval.py src/runs/$r > /dev/null 2>&1; done
Y="0=e139_e055fp,1=e139_plan2,2=e139_edit,3=e170d_shapefirst_vhfollow,4=e139_e005,5=e139_e007,6=e142_chainrw_bankv2,7=e137_bi_compedit"
B=src/experiments/e224_follow_context/out/pred_e224sboth_X.sql
ROUTE_SRC=det TAG=$1 $PY src/experiments/e140_deterministic_route/multiswap_det.py --channel-json src/experiments/reserve_pool/chan_eval.json --x "$2" --y "$Y" > $E/stack_$1.log 2>&1
cp $OUT/pred_$1_X.sql $E/out/
echo "=== $1 对 e224sboth"
$PY src/experiments/e160_shape_values/compare_h1.py $B $E/out/pred_$1_X.sql $1 2>&1 | grep -v "Warning\|it/s\]"
$PY src/experiments/e182_e170_a7/im_boot.py $B $E/out/pred_$1_X.sql "$1 vs e224sboth" 2>&1 | grep -v -i warn
