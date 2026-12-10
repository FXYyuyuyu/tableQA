#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
E=src/experiments/e237_sync_consensus
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python
OUT=/tmp/claude-1008/-data-fxy-workspace-text2sql-multiturn-GPT/a298f15e-510b-4d56-90af-0f2b87b1e008/scratchpad/e112; mkdir -p $OUT $E/out
export PYTHONPATH=src:.
RUNS="e215d_e055fp_lessonfirst e139_plan2 e139_edit e224d_e170_fix e139_e005 e179d_opfirst_a7 e142_chainrw_bankv2 e224d_compedit_fix"
( exec 9>/data/fxy/.chan_eval.lock; flock 9
for r in $RUNS; do $PY src/experiments/reserve_pool/chan_eval.py src/runs/e237d_$r > /dev/null 2>&1; done
$PY - <<'PYEOF' | tee $E/single.log
import json
CH = json.load(open('src/experiments/reserve_pool/chan_eval.json'))
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl')]
fo = [t for t, r in enumerate(R) if r['turn_id'] > 0]
ok = lambda c, t: bool(CH[c]['ts'].get(str(t), False)); acc = lambda c, ts: 100 * sum(ok(c, t) for t in ts) / len(ts)
for a in 'e215d_e055fp_lessonfirst e139_plan2 e139_edit e224d_e170_fix e139_e005 e179d_opfirst_a7 e142_chainrw_bankv2 e224d_compedit_fix'.split():
    b = 'e237d_' + a; w = sum(ok(b, t) and not ok(a, t) for t in fo); l = sum(ok(a, t) and not ok(b, t) for t in fo)
    print(f'{a:<26} 追问 {acc(a,fo):.2f}→{acc(b,fo):.2f}({w}/{l})')
PYEOF
)
X="0=e237d_e215d_e055fp_lessonfirst,1=e237d_e139_plan2,2=e237d_e139_edit,3=e237d_e224d_e170_fix,4=e237d_e139_e005,5=e237d_e179d_opfirst_a7,6=e237d_e142_chainrw_bankv2,7=e237d_e224d_compedit_fix"
src/experiments/e236_pool_prev_hint/stack.sh e237sync "$X"
cp src/experiments/e236_pool_prev_hint/out/pred_e237sync_X.sql $E/out/ 2>/dev/null
echo "=== 完成"
