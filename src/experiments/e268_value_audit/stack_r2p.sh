#!/bin/bash
# e268:同 e236 stack.sh,但候选缓存 = $CJ(R2_PREC=1 重算),修复开关 R2_PREC=1
CJ=src/experiments/e268_value_audit/chan_eval_r2p.json; export R2_PREC=1
cd /data/fxy/workspace/text2sql-multiturn-GPT
exec 9>/data/fxy/.chan_eval.lock; flock 9
E=src/experiments/e236_pool_prev_hint
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python
OUT=/tmp/claude-1008/-data-fxy-workspace-text2sql-multiturn-GPT/a298f15e-510b-4d56-90af-0f2b87b1e008/scratchpad/e112; mkdir -p $OUT
export PYTHONPATH=src:.
for r in $(echo "$2" | tr ',' '\n' | cut -d= -f2); do [ "$r" = NONE ] || CHAN_OUT=$CJ $PY src/experiments/reserve_pool/chan_eval.py src/runs/$r > /dev/null 2>&1; done
Y="0=e139_e055fp,1=e139_plan2,2=e139_edit,3=e170d_shapefirst_vhfollow,4=e139_e005,5=e139_e007,6=e142_chainrw_bankv2,7=e137_bi_compedit"
B=src/experiments/e224_follow_context/out/pred_e224sboth_X.sql
ROUTE_SRC=det TAG=$1 $PY src/experiments/e140_deterministic_route/multiswap_det.py --channel-json $CJ --x "$2" --y "$Y" > $E/stack_$1.log 2>&1
cp $OUT/pred_$1_X.sql $E/out/
echo "=== $1 对 e224sboth"
$PY src/experiments/e160_shape_values/compare_h1.py $B $E/out/pred_$1_X.sql $1 2>&1 | grep -v "Warning\|it/s\]"
$PY src/experiments/e182_e170_a7/im_boot.py $B $E/out/pred_$1_X.sql "$1 vs e224sboth" 2>&1 | grep -v -i warn
