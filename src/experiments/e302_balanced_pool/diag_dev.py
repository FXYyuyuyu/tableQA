#!/usr/bin/env python3
"""e302 dev 反转诊断(官方测试库口径):P1 同步池各链 vs 现役 e241 同名链单链;不展开三链的 dev 单链(对 train);池级 oracle / 简化多数票。"""
import json, os, sys
import numpy as np
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
sys.path[:0] = [REPO, os.path.join(REPO, 'src'), os.path.join(REPO, 'src/experiments/e163_first_error'), os.path.join(REPO, 'src/experiments/e301_pool_diag')]
from mtsql.common import bootstrap_paths; bootstrap_paths()
from first_error import ts
import diag as D
L = lambda r: {(str(t['dialog_id']), t['turn_id']): t for t in map(json.loads, open(os.path.join(REPO, f'src/runs/{r}/traces.jsonl')))}
CUR = ['e241_' + c for c in D.CH]
P1 = ['e302s_e215d_e055fp_lessonfirst', 'e302s_e139_plan2', 'e302s_e142_chainrw_bankv2', 'e302s_e179d_opfirst_a7', 'e302s_e139_e005',
      'e302s_e302d_plan2_nt', 'e302s_e302d_chainrw_nt', 'e302s_e302d_a7_nt']


def main():
    R = {r: L(r) for r in CUR + P1}
    keys = sorted(R[CUR[0]], key=lambda k: (int(k[0]), k[1]))
    jobs = sorted({(R[r][k]['pred_sql'] or '', R[r][k]['gold'], R[r][k]['db_id']) for r in R for k in keys})
    with ProcessPoolExecutor(8) as ex: OK = dict(zip(jobs, ex.map(ts, jobs, chunksize=8)))
    ok = lambda r: np.array([bool(OK[(R[r][k]['pred_sql'] or '', R[r][k]['gold'], R[r][k]['db_id'])]) for k in keys])
    with ProcessPoolExecutor(8) as ex: SG = dict(ex.map(D.sig, sorted({(R[r][k]['pred_sql'] or '', R[r][k]['db_id']) for r in R for k in keys}), chunksize=16))
    for nm, runs in (('现役 e241', CUR), ('P1 同步', P1)):
        O = np.array([ok(r) for r in runs]); mv = []
        for qi, k in enumerate(keys):
            g = defaultdict(list)
            for i, r in enumerate(runs):
                s = SG[(R[r][k]['pred_sql'] or '', R[r][k]['db_id'])]
                if s is not None: g[s].append(i)
            mv.append(bool(g) and O[g[max(g, key=lambda s: (len(g[s]), -min(g[s])))][0], qi])
        print(f'== {nm}:单链均值 {100*O.mean():.2f} oracle {100*O.any(0).mean():.2f} 简化多数票 {100*np.mean(mv):.2f}')
        for r, o in zip(runs, O):
            coe = np.mean([np.mean(~o & ~x) / max(np.mean(~o), 1e-9) for x in O if x is not o])
            print(f'   {r:<40}{100*o.mean():>7.2f} 错时同错 {100*coe:.1f}')
    same = [('e241_e215d_e055fp_lessonfirst', P1[0]), ('e241_e139_plan2', P1[1]), ('e241_e142_chainrw_bankv2', P1[2]), ('e241_e179d_opfirst_a7', P1[3]), ('e241_e139_e005', P1[4])]
    for a, b in same:
        x, y = ok(a), ok(b); print(f'同名链 {a[5:]:<28} {100*x.mean():.2f} → {100*y.mean():.2f}({int((y & ~x).sum())}/{int((x & ~y).sum())})')


if __name__ == '__main__':
    main()
