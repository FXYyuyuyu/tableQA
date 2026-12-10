#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
E=src/experiments/e236_pool_prev_hint
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python
export PYTHONPATH=src:.
( exec 9>/data/fxy/.chan_eval.lock; flock 9
for x in e236d_e170_replace e236d_a7_replace e236d_chainrw_replace; do $PY src/experiments/reserve_pool/chan_eval.py src/runs/$x > /dev/null 2>&1; done
$PY - <<'PYEOF' | tee $E/multi_single.log
import json
from collections import defaultdict
CH = json.load(open('src/experiments/reserve_pool/chan_eval.json'))
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl')]
fo = [t for t, r in enumerate(R) if r['turn_id'] > 0]
ok = lambda c, t: bool(CH[c]['ts'].get(str(t), False)); acc = lambda c, ts: 100 * sum(ok(c, t) for t in ts) / len(ts)
for a, b in (('e215d_e055fp_lessonfirst', 'e236d_replace'), ('e224d_e170_fix', 'e236d_e170_replace'), ('e179d_opfirst_a7', 'e236d_a7_replace'), ('e142_chainrw_bankv2', 'e236d_chainrw_replace')):
    w = sum(ok(b, t) and not ok(a, t) for t in fo); l = sum(ok(a, t) and not ok(b, t) for t in fo)
    print(f'{a:<26} 追问 {acc(a,fo):.2f}→{acc(b,fo):.2f}({w}/{l})')
PYEOF
)
P() { echo "0=$1,1=e139_plan2,2=e139_edit,3=$2,4=e139_e005,5=$3,6=$4,7=e224d_compedit_fix"; }
$E/stack.sh e236s2 "$(P e236d_replace e236d_e170_replace e179d_opfirst_a7 e142_chainrw_bankv2)"
$E/stack.sh e236s3 "$(P e236d_replace e236d_e170_replace e236d_a7_replace e142_chainrw_bankv2)"
$E/stack.sh e236s4 "$(P e236d_replace e236d_e170_replace e236d_a7_replace e236d_chainrw_replace)"
echo "=== 完成"
