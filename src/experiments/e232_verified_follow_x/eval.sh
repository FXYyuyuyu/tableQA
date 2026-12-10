#!/bin/bash
cd /data/fxy/workspace/text2sql-multiturn-GPT
exec 9>/data/fxy/.chan_eval.lock; flock 9
E=src/experiments/e232_verified_follow_x
PY=/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python
export PYTHONPATH=src:.
$PY src/experiments/e193_baserate/labels.py train e232_X 2>&1 | tail -1
cp src/experiments/reserve_pool/chan_eval.json src/experiments/reserve_pool/chan_eval.json.bak_e232
for x in e232d_X e232d_R1; do $PY src/experiments/reserve_pool/chan_eval.py src/runs/$x > /dev/null 2>&1; done
$PY - <<'PYEOF' | tee $E/single.log
import json, sys
from collections import defaultdict
sys.path[:0] = ['.', 'src']
from mtsql.common import bootstrap_paths; bootstrap_paths()
import mtsql.gen.structured as S
E = 'src/experiments/e232_verified_follow_x'; IDX = f'{E}/bank_idx.jsonl'
ND = json.load(open('src/experiments/e193_baserate/nd_labels_train.json'))
CH = json.load(open('src/experiments/reserve_pool/chan_eval.json'))
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl')]
RI = {(str(r['dialog_id']), r['turn_id']): str(i) for i, r in enumerate(R)}
def fired(run, keep):
    T = {(t['dialog_id'], t['turn_id']): t for t in map(json.loads, open(f'src/runs/{run}/traces.jsonl'))}
    return {k for k, t in T.items() if k[1] > 0 and S._ctx_lesson_block(IDX, t['db_id'], T[(k[0], k[1] - 1)]['question'], t['question'], T[(k[0], k[1] - 1)]['pred_sql'], 3, keep)}
def rep(name, ok, keys, a, b, F):
    fo = [k for k in keys if k[1] > 0]; ff = [k for k in fo if k in F]; nf = [k for k in fo if k not in F]
    acc = lambda r, ks: 100 * sum(ok(r, k) for k in ks) / max(len(ks), 1)
    w = lambda ks: sum(ok(b, k) and not ok(a, k) for k in ks); l = lambda ks: sum(ok(a, k) and not ok(b, k) for k in ks)
    D = defaultdict(list)
    for k in keys: D[k[0]].append(k)
    im = lambda r: 100 * sum(all(ok(r, k) for k in ks) for ks in D.values()) / len(D)
    print(f'{name:<12} 追问 {acc(a,fo):.2f}→{acc(b,fo):.2f}({w(fo)}/{l(fo)})  开火 {len(ff)} 轮:{w(ff)}/{l(ff)}  未开火:{w(nf)}/{l(nf)}  单链IM {im(a):.2f}→{im(b):.2f}')
kt = [(t['dialog_id'], t['turn_id']) for t in map(json.loads, open('src/runs/e216_e055fp_firstA/traces.jsonl'))]
rep('train X', lambda r, k: ND.get(f'{r}|{k[0]}|{k[1]}', False), kt, 'e216_e055fp_firstA', 'e232_X', fired('e232_X', f'{E}/keep.jsonl'))
kd = [(str(r['dialog_id']), r['turn_id']) for r in R]
okd = lambda r, k: bool(CH[r]['ts'].get(RI[k], False))
rep('dev X', okd, kd, 'e215d_e055fp_lessonfirst', 'e232d_X', fired('e232d_X', f'{E}/keep.jsonl'))
rep('dev R1', okd, kd, 'e215d_e055fp_lessonfirst', 'e232d_R1', fired('e232d_R1', f'{E}/keep_R1.jsonl'))
rep('dev e230V1', okd, kd, 'e215d_e055fp_lessonfirst', 'e230d_V1', set())
PYEOF
echo "=== 完成"
