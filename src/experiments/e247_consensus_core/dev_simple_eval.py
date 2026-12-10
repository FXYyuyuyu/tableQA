#!/usr/bin/env python3
"""e247:dev 上用与 train 相同的简化多数票(执行签名多数,平票取槽位靠前)+ TS 判对,便于与 train 曲线同口径比较。用法:dev_simple_eval.py <tag|orig> ..."""
import json, os, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e184_sync_gate', 'src/experiments/e163_first_error']
from mtsql.common import bootstrap_paths; bootstrap_paths()
import sync_run as SR
from first_error import ts
BASE = ['e215d_e055fp_lessonfirst', 'e139_plan2', 'e139_edit', 'e224d_e170_fix', 'e139_e005', 'e179d_opfirst_a7', 'e142_chainrw_bankv2', 'e224d_compedit_fix']
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl')]
for tag in sys.argv[1:]:
    runs = BASE if tag == 'orig' else [f'{tag}_{r}' for r in BASE]
    T = [{(t['dialog_id'], t['turn_id']): t['pred_sql'] or '' for t in map(json.loads, open(f'src/runs/{r}/traces.jsonl'))} for r in runs]
    vote = []
    for r in R:
        k = (str(r['dialog_id']), r['turn_id']); sq = [t[k] for t in T]; grp = {}
        for i, s in enumerate(sq):
            sg = SR.sig(s, r['db_id'], 'sparc')
            if sg is not None: grp.setdefault(sg, []).append(i)
        vote.append(sq[min(grp[max(grp, key=lambda x: (len(grp[x]), -min(grp[x])))])] if grp else sq[0])
    with ProcessPoolExecutor(16) as ex: ok = list(ex.map(ts, [(s, r['gold'], r['db_id']) for s, r in zip(vote, R)], chunksize=8))
    D = defaultdict(list)
    for i, r in enumerate(R): D[r['dialog_id']].append(i)
    fo = [i for i, r in enumerate(R) if r['turn_id'] > 0]
    print(f'{tag:<10} 池 QM {100*sum(ok)/len(ok):.2f}  池 IM {100*sum(all(ok[i] for i in ix) for ix in D.values())/len(D):.2f}  池追问 {100*sum(ok[i] for i in fo)/len(fo):.2f}', flush=True)
