#!/usr/bin/env python3
"""e253 train 评估:① 4 条加形状单链 vs 原链(全部 / 追问正确率、投影 = gold 率);② 同步共识池 e253t5 vs e247t5(简化多数票,官方语义):QM / IM / 追问 / 赢输。"""
import json, os, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e184_sync_gate', 'src/experiments/e193_baserate', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e249_how_oracle']
from mtsql.common import bootstrap_paths; bootstrap_paths()
import sync_run as SR
sys.argv = sys.argv[:1] + ['train']
import proj_j5 as PJ

BASE = ['e216_e055fp_firstA', 'e147_plan2', 'e147_edit', 'e170_shapefirst_vhfollow', 'e147_e005', 'e179_opfirst_a7', 'e147_chainrw_v2', 'e147_compedit']
NEW = dict(zip([0, 3, 4, 7], ['e253t_e055fp', 'e253t_e170', 'e253t_e005', 'e253t_compedit']))


def judge(a):
    import nodistinct as N
    from transform_probe import canon
    s, g, db = a; p = N.job((s or '', db))[1]; q = N.job((g, db))[1]
    return p is not None and q is not None and canon(p) == canon(q)


def load(r): return {(str(t['dialog_id']), t['turn_id']): t for t in map(json.loads, open(f'src/runs/{r}/traces.jsonl'))}


def evaluate(runs):
    T = [load(r) for r in runs]; keys = sorted(T[0], key=lambda k: (int(k[0]), k[1]))
    jobs = [(T[c][k]['pred_sql'] or '', T[c][k]['gold'], T[c][k]['db_id']) for c in range(len(runs)) for k in keys]
    with ProcessPoolExecutor(20) as ex: R = list(ex.map(judge, jobs, chunksize=16))
    n = len(keys); ok = [dict(zip(keys, R[c * n:(c + 1) * n])) for c in range(len(runs))]
    return T, keys, ok


def vote(T, k):
    db = T[0][k]['db_id']; grp = {}
    for c in range(len(T)):
        s = SR.sig(T[c][k]['pred_sql'] or '', db, 'sparc')
        if s is not None: grp.setdefault(s, []).append(c)
    return min(grp[max(grp, key=lambda x: (len(grp[x]), -min(grp[x])))]) if grp else 0


def main():
    old = [BASE[i] for i in NEW]; new = list(NEW.values())
    T, keys, ok = evaluate(old + new)
    fo = [k for k in keys if k[1] > 0]
    print('== 单链(全部 / 追问 / 投影 = gold)')
    for i, (a, b) in enumerate(zip(old, new)):
        oa, ob = ok[i], ok[i + 4]
        pa = sum(PJ.proj(T[i][k]['pred_sql']) == PJ.proj(T[i][k]['gold']) for k in keys); pb = sum(PJ.proj(T[i + 4][k]['pred_sql']) == PJ.proj(T[i][k]['gold']) for k in keys)
        print(f'  {a:<26} {100*sum(oa.values())/len(keys):.2f}/{100*sum(oa[k] for k in fo)/len(fo):.2f}/{100*pa/len(keys):.1f}  →  '
              f'{100*sum(ob.values())/len(keys):.2f}/{100*sum(ob[k] for k in fo)/len(fo):.2f}/{100*pb/len(keys):.1f}  改对/改错 {sum(ob[k] and not oa[k] for k in keys)}/{sum(oa[k] and not ob[k] for k in keys)}')
    pools = {'e247t5': [f'e247t5_{r}' for r in BASE], 'e253t5': [f'e253t5_{NEW[i]}' if i in NEW else f'e253t5_{r}' for i, r in enumerate(BASE)]}
    res = {}
    for tag, runs in pools.items():
        T2, keys2, ok2 = evaluate(runs)
        v = {k: ok2[vote(T2, k)][k] for k in keys2}; D = defaultdict(list)
        for k in keys2: D[k[0]].append(v[k])
        fo2 = [k for k in keys2 if k[1] > 0]
        res[tag] = v
        print(f'== 池 {tag}:QM {100*sum(v.values())/len(v):.2f}  IM {100*sum(all(x) for x in D.values())/len(D):.2f}  追问 {100*sum(v[k] for k in fo2)/len(fo2):.2f}')
    a, b = res['e247t5'], res['e253t5']
    print(f'   e253t5 对 e247t5 赢/输 {sum(b[k] and not a[k] for k in a)}/{sum(a[k] and not b[k] for k in a)}')


if __name__ == '__main__':
    main()
