#!/usr/bin/env python3
"""e260 train 评估:单链首轮(带程式 vs 同引擎基线)+ 池首轮数票(e247t5 池的槽 0 / 槽 3 首轮分别换成 基线 / 带程式 版)。"""
import json, os, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e184_sync_gate', 'src/experiments/e193_baserate', 'src/experiments/e149_oracle_anatomy']
from mtsql.common import bootstrap_paths; bootstrap_paths()
import sync_run as SR
POOL = ['e216_e055fp_firstA', 'e147_plan2', 'e147_edit', 'e170_shapefirst_vhfollow', 'e147_e005', 'e179_opfirst_a7', 'e147_chainrw_v2', 'e147_compedit']
def judge(a):
    import nodistinct as N
    from transform_probe import canon
    s, g, db = a; p = N.job((s or '', db))[1]; q = N.job((g, db))[1]
    return p is not None and q is not None and canon(p) == canon(q)
F = lambda r: {str(t['dialog_id']): t for t in map(json.loads, open(f'src/runs/{r}/traces.jsonl')) if t['turn_id'] == 0}
P = [F(f'e247t5_{r}') for r in POOL]; keys = sorted(P[0], key=int)
V = {v: {c: F(f'e260t_{v}_{c}') for c in ('e055fp', 'e170')} for v in ('base', 'prog')}
G = {k: (P[0][k]['gold'], P[0][k]['db_id']) for k in keys}
allq = sorted({(t[k]['pred_sql'] or '', *G[k]) for t in P + [V[v][c] for v in V for c in V[v]] for k in keys})
with ProcessPoolExecutor(16) as ex: R = dict(zip(allq, ex.map(judge, allq, chunksize=16)))
ok = lambda t, k: R[(t[k]['pred_sql'] or '', *G[k])]
print(f'train 首轮 {len(keys)} 轮(官方语义)')
for c in ('e055fp', 'e170'):
    b, p = V['base'][c], V['prog'][c]
    w = sum(ok(p, k) and not ok(b, k) for k in keys); l = sum(ok(b, k) and not ok(p, k) for k in keys)
    print(f'  {c:<7} 基线 {100*sum(ok(b, k) for k in keys)/len(keys):.2f} → 带程式 {100*sum(ok(p, k) for k in keys)/len(keys):.2f}  改对/改错 {w}/{l}')
def vote(cols, k):
    grp = defaultdict(list)
    for i, t in enumerate(cols):
        s = SR.sig(t[k]['pred_sql'] or '', G[k][1], 'sparc')
        if s is not None: grp[s].append(i)
    if not grp: return ok(cols[0], k)
    w = max(grp, key=lambda s: (len(grp[s]), -min(grp[s]))); return ok(cols[min(grp[w])], k)
for v in ('base', 'prog'):
    cols = list(P); cols[0] = V[v]['e055fp']; cols[3] = V[v]['e170']
    print(f'  池首轮数票(槽 0/3 = {v}):{100*sum(vote(cols, k) for k in keys)/len(keys):.2f}')
