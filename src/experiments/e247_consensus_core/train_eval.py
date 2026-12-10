#!/usr/bin/env python3
"""e247 train 镜像集上共识纠偏阈值曲线的评估:每个 tag 的 8 链输出 → 简化多数票(执行签名多数,平票取槽位靠前)→ 官方语义判对(去 DISTINCT 后执行结果对 gold)。
报池级 QM(逐轮)、IM(整段全对)、追问 QM,以及 8 链平均单链追问。用法:train_eval.py <tag|orig> ..."""
import json, os, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e184_sync_gate', 'src/experiments/e193_baserate', 'src/experiments/e149_oracle_anatomy']
from mtsql.common import bootstrap_paths; bootstrap_paths()
import sync_run as SR
import nodistinct as N
from transform_probe import canon
BASE = ['e216_e055fp_firstA', 'e147_plan2', 'e147_edit', 'e170_shapefirst_vhfollow', 'e147_e005', 'e179_opfirst_a7', 'e147_chainrw_v2', 'e147_compedit']
G = {(t['dialog_id'], t['turn_id']): (t['gold'], t['db_id']) for t in map(json.loads, open('src/runs/e216_e055fp_firstA/traces.jsonl'))}
def job(a):
    s, g, db = a; p = N.job((s or '', db))[1]; q = N.job((g, db))[1]
    return p is not None and q is not None and canon(p) == canon(q)
for tag in sys.argv[1:]:
    runs = BASE if tag == 'orig' else [f'{tag}_{r}' for r in BASE]
    T = [{(t['dialog_id'], t['turn_id']): t['pred_sql'] or '' for t in map(json.loads, open(f'src/runs/{r}/traces.jsonl'))} for r in runs]
    keys = sorted(G, key=lambda k: (int(k[0]), k[1])); vote = []
    for k in keys:
        g, db = G[k]; sq = [t[k] for t in T]; grp = {}
        for i, s in enumerate(sq):
            sg = SR.sig(s, db, 'sparc')
            if sg is not None: grp.setdefault(sg, []).append(i)
        vote.append(sq[min(grp[max(grp, key=lambda x: (len(grp[x]), -min(grp[x])))])] if grp else sq[0])
    with ProcessPoolExecutor(16) as ex:
        ok = list(ex.map(job, [(s, G[k][0], G[k][1]) for s, k in zip(vote, keys)], chunksize=8))
        chain_ok = [list(ex.map(job, [(T[c][k], G[k][0], G[k][1]) for k in keys], chunksize=8)) for c in range(8)]
    D = defaultdict(list)
    for i, k in enumerate(keys): D[k[0]].append(i)
    fo = [i for i, k in enumerate(keys) if k[1] > 0]
    qm = 100 * sum(ok) / len(ok); im = 100 * sum(all(ok[i] for i in ix) for ix in D.values()) / len(D)
    fq = 100 * sum(ok[i] for i in fo) / len(fo); sc = sum(100 * sum(c[i] for i in fo) / len(fo) for c in chain_ok) / 8
    print(f'{tag:<10} 池 QM {qm:.2f}  池 IM {im:.2f}  池追问 {fq:.2f}  8 链平均单链追问 {sc:.2f}', flush=True)
