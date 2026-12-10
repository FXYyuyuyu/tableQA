#!/usr/bin/env python3
"""e262 dev 首轮评估(TS):单链(同引擎对照)+ 池首轮简化数票(e241 dev 池对应槽替换)。"""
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
RUNS = ['none_e170', 'shared_e170', 'own_e170', 'none_e005', 'shared_e005', 'own_e005', 'none_compedit', 'shared_compedit', 'own_compedit',
        'base_e055fp', 'prog_e055fp', 'prog_e170']
V = {r: F(f'e262_{r}') for r in RUNS}
G = {k: (P[0][k]['gold'], P[0][k]['db_id']) for k in keys}
allq = sorted({(t[k]['pred_sql'] or '', *G[k]) for t in P + list(V.values()) for k in keys})
with ProcessPoolExecutor(16) as ex: R = dict(zip(allq, map(bool, ex.map(ts, allq, chunksize=8))))
ok = lambda t, k: R[(t[k]['pred_sql'] or '', *G[k])]
acc = lambda t: 100 * sum(ok(t, k) for k in keys) / len(keys)
wl = lambda a, b: (sum(ok(b, k) and not ok(a, k) for k in keys), sum(ok(a, k) and not ok(b, k) for k in keys))
print(f'dev 首轮 {len(keys)} 轮(TS)')
for c in ('e170', 'e005', 'compedit'):
    n = V[f'none_{c}']; s = V[f'shared_{c}']; o = V[f'own_{c}']
    print(f'  e261 {c:<9} 无经验 {acc(n):.2f} | 共享库 {acc(s):.2f} {wl(n, s)} | 自建库 {acc(o):.2f} {wl(n, o)}')
print(f'  e260 e055fp 基线 {acc(V["base_e055fp"]):.2f} → 带程式 {acc(V["prog_e055fp"]):.2f} {wl(V["base_e055fp"], V["prog_e055fp"])}')
print(f'  e260 e170   基线 {acc(V["none_e170"]):.2f} → 带程式 {acc(V["prog_e170"]):.2f} {wl(V["none_e170"], V["prog_e170"])}')


def vote(cols, k):
    grp = defaultdict(list)
    for i, t in enumerate(cols):
        s = SR.sig(t[k]['pred_sql'] or '', G[k][1], 'sparc')
        if s is not None: grp[s].append(i)
    if not grp: return ok(cols[0], k)
    w = max(grp, key=lambda s: (len(grp[s]), -min(grp[s]))); return ok(cols[min(grp[w])], k)


def pool(repl, tag):
    cols = list(P)
    for slot, r in repl.items(): cols[slot] = V[r]
    agr = sum(SR.sig(cols[a][k]['pred_sql'] or '', G[k][1], 'sparc') == SR.sig(cols[b][k]['pred_sql'] or '', G[k][1], 'sparc')
              for a in range(8) for b in range(a + 1, 8) for k in keys) / (28 * len(keys))
    v = [vote(cols, k) for k in keys]
    print(f'  池首轮数票 {tag:<28} {100*sum(v)/len(keys):.2f}  两两一致 {100*agr:.1f}%')
    return v
print('池(e241 dev 池,替换槽 3 e170 / 4 e005 / 7 编辑词表;槽 0 e055fp):')
a = pool({3: 'none_e170', 4: 'none_e005', 7: 'none_compedit'}, '三槽 无经验(同引擎对照)')
b = pool({3: 'shared_e170', 4: 'shared_e005', 7: 'shared_compedit'}, '三槽 共享库')
c = pool({3: 'own_e170', 4: 'own_e005', 7: 'own_compedit'}, '三槽 自建库')
print(f'    自建库 对 无经验 赢/输 {sum(y and not x for x, y in zip(a, c))}/{sum(x and not y for x, y in zip(a, c))};共享库 对 无经验 {sum(y and not x for x, y in zip(a, b))}/{sum(x and not y for x, y in zip(a, b))}')
d = pool({0: 'base_e055fp', 3: 'none_e170'}, 'e260 槽 0/3 基线')
e = pool({0: 'prog_e055fp', 3: 'prog_e170'}, 'e260 槽 0/3 带程式')
print(f'    e260 带程式 对 基线 赢/输 {sum(y and not x for x, y in zip(d, e))}/{sum(x and not y for x, y in zip(d, e))}')
