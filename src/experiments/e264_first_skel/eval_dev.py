#!/usr/bin/env python3
"""e264 / e266 dev 首轮(TS):单链对 e262 同引擎基线;池首轮数票 = e241 dev 池槽 0(e055fp)/ 3(e170)替换。"""
import json, os, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e184_sync_gate', 'src/experiments/e163_first_error']
from mtsql.common import bootstrap_paths; bootstrap_paths()
import sync_run as SR
from first_error import ts
POOL = ['e215d_e055fp_lessonfirst', 'e139_plan2', 'e139_edit', 'e224d_e170_fix', 'e139_e005', 'e179d_opfirst_a7', 'e142_chainrw_bankv2', 'e224d_compedit_fix']
F = lambda r: {str(t['dialog_id']): t for t in map(json.loads, open(f'src/runs/{r}/traces.jsonl')) if t['turn_id'] == 0}
P = [F(f'e241_{r}') for r in POOL]; keys = sorted(P[0], key=int)
V = {('base', 'e055fp'): F('e262_base_e055fp'), ('base', 'e170'): F('e262_none_e170')}
VAR = [v for v in ('e264d_skel', 'e266d_role') if all(os.path.exists(f'src/runs/{v}_{c}/traces.jsonl') and sum(1 for _ in open(f'src/runs/{v}_{c}/traces.jsonl')) >= 422 for c in ('e055fp', 'e170'))]
for v in VAR:
    for c in ('e055fp', 'e170'): V[v, c] = F(f'{v}_{c}')
G = {k: (P[0][k]['gold'], P[0][k]['db_id']) for k in keys}
for (v, c), t in V.items(): assert len(t) == len(keys), (v, c, len(t))
allq = sorted({(t[k]['pred_sql'] or '', *G[k]) for t in P + list(V.values()) for k in keys})
with ProcessPoolExecutor(16) as ex: R = dict(zip(allq, map(bool, ex.map(ts, allq, chunksize=8))))
ok = lambda t, k: R[(t[k]['pred_sql'] or '', *G[k])]
acc = lambda t: 100 * sum(ok(t, k) for k in keys) / len(keys)
wl = lambda a, b: (sum(ok(b, k) and not ok(a, k) for k in keys), sum(ok(a, k) and not ok(b, k) for k in keys))
print(f'dev 首轮 {len(keys)} 轮(TS)')
for c in ('e055fp', 'e170'):
    b = V['base', c]; print(f'  {c:<7} 基线 {acc(b):.2f}' + ''.join(f' | {v} {acc(V[v, c]):.2f} {wl(b, V[v, c])}' for v in VAR))


def vote(cols, k):
    grp = defaultdict(list)
    for i, t in enumerate(cols):
        s = SR.sig(t[k]['pred_sql'] or '', G[k][1], 'sparc')
        if s is not None: grp[s].append(i)
    if not grp: return ok(cols[0], k)
    w = max(grp, key=lambda s: (len(grp[s]), -min(grp[s]))); return ok(cols[min(grp[w])], k)


res = {}
for v in ['base'] + VAR:
    cols = list(P); cols[0] = V[v, 'e055fp']; cols[3] = V[v, 'e170']; res[v] = [vote(cols, k) for k in keys]
    print(f'  池首轮数票(槽 0/3 = {v}):{100*sum(res[v])/len(keys):.2f}' + ('' if v == 'base' else f'  对基线 赢/输 {sum(y and not x for x, y in zip(res["base"], res[v]))}/{sum(x and not y for x, y in zip(res["base"], res[v]))}'))
