#!/usr/bin/env python3
"""e254 补充(用户第 2 点):首轮弱共识(8 链最大簇 < 5 票)时追加"带首轮经验"的投票者(e217 各链首轮)。train J5,官方语义。"""
import json, os, sys
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e184_sync_gate', 'src/experiments/e193_baserate', 'src/experiments/e149_oracle_anatomy']
from mtsql.common import bootstrap_paths; bootstrap_paths()
import sync_run as SR
POOL = ['e216_e055fp_firstA', 'e147_plan2', 'e147_edit', 'e170_shapefirst_vhfollow', 'e147_e005', 'e179_opfirst_a7', 'e147_chainrw_v2', 'e147_compedit']
EX = {'5 条': ['e217_e170_first', 'e217_compedit_first', 'e217_plan2_first', 'e217_chainrw_first', 'e217_a7_first'], '2 条结构化': ['e217_e170_first', 'e217_compedit_first']}
def judge(a):
    import nodistinct as N
    from transform_probe import canon
    s, g, db = a; p = N.job((s or '', db))[1]; q = N.job((g, db))[1]
    return p is not None and q is not None and canon(p) == canon(q)
L = lambda r: {(str(t['dialog_id']), t['turn_id']): t for t in map(json.loads, open(f'src/runs/{r}/traces.jsonl')) if t['turn_id'] == 0}
T = [L(r) for r in POOL]; keys = sorted(T[0], key=lambda k: int(k[0]))
def vote(sqls, db):
    grp = {}
    for i, s in enumerate(sqls):
        g = SR.sig(s, db, 'sparc')
        if g is not None: grp.setdefault(g, []).append(i)
    if not grp: return sqls[0], 0
    w = max(grp, key=lambda x: (len(grp[x]), -min(grp[x]))); return sqls[min(grp[w])], len(grp[w])
for nm, extra in EX.items():
    X = [L(r) for r in extra]; base = {}; new = {}; weak = []
    for k in keys:
        db = T[0][k]['db_id']; s8 = [t[k]['pred_sql'] or '' for t in T]
        v0, n0 = vote(s8, db); base[k] = v0; new[k] = v0
        if n0 < 5: weak.append(k); new[k] = vote(s8 + [x[k]['pred_sql'] or '' for x in X], db)[0]
    with ProcessPoolExecutor(16) as ex:
        a = dict(zip(keys, ex.map(judge, [(base[k], T[0][k]['gold'], T[0][k]['db_id']) for k in keys])))
        b = dict(zip(keys, ex.map(judge, [(new[k], T[0][k]['gold'], T[0][k]['db_id']) for k in keys])))
    print(f'train 首轮 {len(keys)},弱共识 {len(weak)} 轮:原 {sum(a[k] for k in weak)} 对 → 追加{nm} {sum(b[k] for k in weak)} 对;赢/输 {sum(b[k] and not a[k] for k in keys)}/{sum(a[k] and not b[k] for k in keys)}')
