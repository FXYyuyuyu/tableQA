#!/usr/bin/env python3
"""e264 / e266 train 评估(镜像集首轮 420,官方语义):单链对 e260 同引擎基线;池首轮数票 = e247t5 池槽 0(e055fp)/ 3(e170)替换。"""
import json, os, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e184_sync_gate', 'src/experiments/e193_baserate', 'src/experiments/e149_oracle_anatomy']
from mtsql.common import bootstrap_paths; bootstrap_paths()
import sync_run as SR
POOL = ['e216_e055fp_firstA', 'e147_plan2', 'e147_edit', 'e170_shapefirst_vhfollow', 'e147_e005', 'e179_opfirst_a7', 'e147_chainrw_v2', 'e147_compedit']
VAR = [v for v in ('e264t_skel', 'e266t_role') if all(os.path.exists(f'src/runs/{v}_{c}/traces.jsonl') for c in ('e055fp', 'e170'))]


def judge(a):
    import nodistinct as N
    from transform_probe import canon
    s, g, db = a; p = N.job((s or '', db))[1]; q = N.job((g, db))[1]
    return p is not None and q is not None and canon(p) == canon(q)


F = lambda r: {str(t['dialog_id']): t for t in map(json.loads, open(f'src/runs/{r}/traces.jsonl')) if t['turn_id'] == 0}
P = [F(f'e247t5_{r}') for r in POOL]; keys = sorted(P[0], key=int)
V = {('base', c): F(f'e260t_base_{c}') for c in ('e055fp', 'e170')}
for v in VAR:
    for c in ('e055fp', 'e170'): V[v, c] = F(f'{v}_{c}')
G = {k: (P[0][k]['gold'], P[0][k]['db_id']) for k in keys}
for (v, c), t in V.items():
    assert len(t) == len(keys) and all(t[k]['question'] == P[0][k]['question'] for k in keys), (v, c, len(t))
allq = sorted({(t[k]['pred_sql'] or '', *G[k]) for t in P + list(V.values()) for k in keys})
with ProcessPoolExecutor(16) as ex: R = dict(zip(allq, ex.map(judge, allq, chunksize=16)))
ok = lambda t, k: R[(t[k]['pred_sql'] or '', *G[k])]
acc = lambda t: 100 * sum(ok(t, k) for k in keys) / len(keys)
wl = lambda a, b: (sum(ok(b, k) and not ok(a, k) for k in keys), sum(ok(a, k) and not ok(b, k) for k in keys))
same = lambda a, b: 100 * sum((a[k]['pred_sql'] or '') == (b[k]['pred_sql'] or '') for k in keys) / len(keys)
print(f'train 镜像集首轮 {len(keys)} 轮(官方语义)')
for c in ('e055fp', 'e170'):
    b = V['base', c]
    print(f'  {c:<7} 基线 {acc(b):.2f}' + ''.join(f' | {v} {acc(V[v, c]):.2f} {wl(b, V[v, c])} SQL 不变 {same(b, V[v, c]):.0f}%' for v in VAR))


def vote(cols, k):
    grp = defaultdict(list)
    for i, t in enumerate(cols):
        s = SR.sig(t[k]['pred_sql'] or '', G[k][1], 'sparc')
        if s is not None: grp[s].append(i)
    if not grp: return ok(cols[0], k)
    w = max(grp, key=lambda s: (len(grp[s]), -min(grp[s]))); return ok(cols[min(grp[w])], k)


res = {}
for v in ['base'] + VAR:
    cols = list(P); cols[0] = V[v, 'e055fp']; cols[3] = V[v, 'e170']
    res[v] = [vote(cols, k) for k in keys]
    print(f'  池首轮数票(槽 0/3 = {v}):{100*sum(res[v])/len(keys):.2f}' + ('' if v == 'base' else f'  对基线 赢/输 {sum(y and not x for x, y in zip(res["base"], res[v]))}/{sum(x and not y for x, y in zip(res["base"], res[v]))}'))
