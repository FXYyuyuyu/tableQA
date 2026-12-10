#!/usr/bin/env python3
"""e261 train 评估(镜像集首轮,官方语义):三链各 无经验(= 建库运行的镜像子集,同配置同引擎)/ 共享库 e212 / 自建库;
池首轮数票:e247t5 池的 e170(槽 3)/ e005(槽 4)/ 编辑词表(槽 7)首轮依次换成三种变体。"""
import json, os, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e184_sync_gate', 'src/experiments/e193_baserate', 'src/experiments/e149_oracle_anatomy']
from mtsql.common import bootstrap_paths; bootstrap_paths()
import sync_run as SR
POOL = ['e216_e055fp_firstA', 'e147_plan2', 'e147_edit', 'e170_shapefirst_vhfollow', 'e147_e005', 'e179_opfirst_a7', 'e147_chainrw_v2', 'e147_compedit']
SLOT = {'e170_fix': 3, 'e005': 4, 'compedit_fix': 7}
IDS = json.load(open('src/experiments/e147_train_mirror/mirror_ids.json'))


def judge(a):
    import nodistinct as N
    from transform_probe import canon
    s, g, db = a; p = N.job((s or '', db))[1]; q = N.job((g, db))[1]
    return p is not None and q is not None and canon(p) == canon(q)


F = lambda r: {str(t['dialog_id']): t for t in map(json.loads, open(f'src/runs/{r}/traces.jsonl')) if t['turn_id'] == 0}
P = [F(f'e247t5_{r}') for r in POOL]; keys = sorted(P[0], key=int)
V = {}
for c in SLOT:
    full = F(f'e261b_{c}'); V['none', c] = {str(i): full[str(IDS[i])] for i in range(len(IDS))}
    for v in ('shared', 'own'): V[v, c] = F(f'e261t_{v}_{c}')
G = {k: (P[0][k]['gold'], P[0][k]['db_id']) for k in keys}
for (v, c), t in V.items():
    assert all(t[k]['question'] == P[0][k]['question'] for k in keys), (v, c)
allq = sorted({(t[k]['pred_sql'] or '', *G[k]) for t in P + list(V.values()) for k in keys})
with ProcessPoolExecutor(16) as ex: R = dict(zip(allq, ex.map(judge, allq, chunksize=16)))
ok = lambda t, k: R[(t[k]['pred_sql'] or '', *G[k])]
acc = lambda t: 100 * sum(ok(t, k) for k in keys) / len(keys)
print(f'train 镜像集首轮 {len(keys)} 轮(官方语义)')
tot = defaultdict(int)
for c in SLOT:
    b = V['none', c]
    line = f'  {c:<13} 无经验 {acc(b):.2f}'
    for v in ('shared', 'own'):
        t = V[v, c]; w = sum(ok(t, k) and not ok(b, k) for k in keys); l = sum(ok(b, k) and not ok(t, k) for k in keys)
        tot[v, 'w'] += w; tot[v, 'l'] += l; line += f'  | {"共享库" if v == "shared" else "自建库"} {acc(t):.2f}({w}/{l})'
    print(line)
print(f'  三链合计 共享库 {tot["shared", "w"]}/{tot["shared", "l"]}  自建库 {tot["own", "w"]}/{tot["own", "l"]}')


def vote(cols, k):
    grp = defaultdict(list)
    for i, t in enumerate(cols):
        s = SR.sig(t[k]['pred_sql'] or '', G[k][1], 'sparc')
        if s is not None: grp[s].append(i)
    if not grp: return ok(cols[0], k)
    w = max(grp, key=lambda s: (len(grp[s]), -min(grp[s]))); return ok(cols[min(grp[w])], k)


for v in ('none', 'shared', 'own'):
    cols = list(P)
    for c, s in SLOT.items(): cols[s] = V[v, c]
    print(f'  池首轮数票(三槽 = {v}):{100*sum(vote(cols, k) for k in keys)/len(keys):.2f};两两一致率 '
          f'{100*sum(SR.sig(cols[a][k]["pred_sql"] or "", G[k][1], "sparc") == SR.sig(cols[b][k]["pred_sql"] or "", G[k][1], "sparc") for a in range(8) for b in range(a + 1, 8) for k in keys)/(28*len(keys)):.1f}%')
