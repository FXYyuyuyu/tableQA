#!/bin/bash
# 用法:iter.sh <k>(读 hint_it<k>.jsonl,写 tag e239i<k>,生成 hint_it<k+1>.jsonl)
cd /data/fxy/workspace/text2sql-multiturn-GPT
E=src/experiments/e239_final_consensus; K=$1; N=$((K+1)); TAG=e239i$K
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python
export PYTHONPATH=src:.
$PY src/experiments/e225_follow_form/check_engine.py > $E/check_engine_$K.log 2>&1 || { echo "引擎不一致,停止"; exit 1; }
$PY src/experiments/e237_sync_consensus/sync_consensus.py dev --mode final --hint $E/hint_it$K.jsonl --tag $TAG 2>&1 | grep -v "^\[" | tail -2
X=""; i=0; for r in e215d_e055fp_lessonfirst e139_plan2 e139_edit e224d_e170_fix e139_e005 e179d_opfirst_a7 e142_chainrw_bankv2 e224d_compedit_fix; do X="$X$([ $i -gt 0 ] && echo ,)$i=${TAG}_$r"; i=$((i+1)); done
src/experiments/e236_pool_prev_hint/stack.sh $TAG "$X"
$PY $E/make_hint.py src/experiments/e236_pool_prev_hint/out/pred_${TAG}_X.sql $E/hint_it$N.jsonl > /dev/null 2>&1
python3 - <<PYEOF
import json
a={(x['dialog_id'],x['turn_id']):x['sql'] for x in map(json.loads,open('$E/hint_it$K.jsonl'))}
b={(x['dialog_id'],x['turn_id']):x['sql'] for x in map(json.loads,open('$E/hint_it$N.jsonl'))}
d=[k for k in a if a[k]!=b[k]]
print(f'迭代 $K → $N:最终答案 SQL 不同 {len(d)} / {len(a)} 轮(其中非末轮、会作为下一轮共识的 {sum(1 for k in d if (k[0],k[1]+1) in a)})')
PYEOF
echo "=== 迭代 $K 完成 $(date +%H:%M)"
