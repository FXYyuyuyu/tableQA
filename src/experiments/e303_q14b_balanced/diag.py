#!/usr/bin/env python3
"""e303 14B 均衡池诊断(dev 官方测试库口径,chan_eval_r2p 判对):现有 14B 池 vs P1(4 程式 × 展开 / 不展开)。复用 e301 的计算。"""
import json, os, sys
import numpy as np
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
sys.path[:0] = [REPO, os.path.join(REPO, 'src'), os.path.join(REPO, 'src/experiments/e301_pool_diag')]
import diag as D
P = 'q14bs5_q14b_'
POOLS = {'14B 现有池': [P + c for c in D.CH],
         '14B 均衡池 P1': [P + 'e215d_e055fp_lessonfirst', P + 'e139_plan2', P + 'e142_chainrw_bankv2', P + 'e179d_opfirst_a7',
                        P + 'e139_e005', 'q14b_e303_plan2_nt', 'q14b_e303_chainrw_nt', 'q14b_e303_a7_nt']}


def main():
    C = json.load(open(f'{REPO}/src/experiments/e268_value_audit/chan_eval_r2p.json'))
    R = [json.loads(l) for l in open(f'{REPO}/src/experiments/e081_contrastive/cache.jsonl')]
    for nm, runs in POOLS.items():
        keys = sorted(C[runs[0]]['ts'], key=int)
        ok = np.array([[bool(C[r]['ts'][k]) for r in runs] for k in keys])
        jobs = sorted({(C[r]['sql'][k] or '', R[int(k)]['db_id']) for r in runs for k in keys})
        with ProcessPoolExecutor(20) as ex: SG = dict(ex.map(D.sig, jobs, chunksize=16))
        sg = [[SG[(C[r]['sql'][k] or '', R[int(k)]['db_id'])] for r in runs] for k in keys]
        mv = []
        for row, o in zip(sg, ok):
            g = defaultdict(list)
            for i, s in enumerate(row):
                if s is not None: g[s].append(i)
            if not g: mv.append(False); continue
            w = max(g, key=lambda s: (len(g[s]), -min(g[s]))); mv.append(o[g[w][0]])
        print(f'== {nm}:单链均值 {100*ok.mean():.2f},oracle {100*ok.any(1).mean():.2f},简化多数票 {100*np.mean(mv):.2f}', flush=True)
        for i, r in enumerate(runs):
            coe = np.mean([np.mean(~ok[:, i] & ~ok[:, j]) / max(np.mean(~ok[:, i]), 1e-9) for j in range(8) if j != i])
            print(f'   {r:<44}{100*ok[:, i].mean():>7.2f} 错时同错 {100*coe:.1f} 独有 {int(sum(ok[:, i] & (ok.sum(1) == 1)))}', flush=True)


if __name__ == '__main__':
    main()
