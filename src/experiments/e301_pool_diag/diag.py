#!/usr/bin/env python3
"""e301 候选池多样性诊断(dev 官方测试库口径,chan_eval_r2p 判对):8B 现役池(e241_*)vs 14B 池(q14bs5_*)。
单链准确率、与其余链执行结果一致率、错时同错率、独有正解、oracle(任一链对)、简化多数票(原库执行签名,平票取槽位靠前)。"""
import json, os, sys
import numpy as np
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
sys.path[:0] = [REPO, os.path.join(REPO, 'src'), os.path.join(REPO, 'src/experiments/e273_select_train')]
CH = ['e215d_e055fp_lessonfirst', 'e139_plan2', 'e139_edit', 'e224d_e170_fix', 'e139_e005', 'e179d_opfirst_a7', 'e142_chainrw_bankv2', 'e224d_compedit_fix']
SHORT = ['e055fp', 'plan2', 'edit*', 'e170', 'e005*', 'A7', 'chainrw', 'compedit']


def sig(a):
    import sel as S
    sql, db = a; e = S.exq(sql, db); return a, (e['sig'] if e else None)


def main():
    C = json.load(open(f'{REPO}/src/experiments/e268_value_audit/chan_eval_r2p.json'))
    R = [json.loads(l) for l in open(f'{REPO}/src/experiments/e081_contrastive/cache.jsonl')]
    P = (('8B 现役池', 'e241_'), ('14B 池', 'q14bs5_q14b_'))
    for nm, pre in [p for p in P if len(sys.argv) < 2 or p[1] in sys.argv[1:]]:
        runs = [pre + c for c in CH]
        if not all(r in C for r in runs): print(nm, '缺 chan_eval'); continue
        keys = sorted(C[runs[0]]['ts'], key=int)
        ok = np.array([[bool(C[r]['ts'][k]) for r in runs] for k in keys])
        jobs = sorted({(C[r]['sql'][k] or '', R[int(k)]['db_id']) for r in runs for k in keys})
        with ProcessPoolExecutor(20) as ex: SG = dict(ex.map(sig, jobs, chunksize=16))
        sg = [[SG[(C[r]['sql'][k] or '', R[int(k)]['db_id'])] for r in runs] for k in keys]
        mv = []
        for row, o in zip(sg, ok):
            g = defaultdict(list)
            for i, s in enumerate(row):
                if s is not None: g[s].append(i)
            if not g: mv.append(False); continue
            w = max(g, key=lambda s: (len(g[s]), -min(g[s]))); mv.append(o[g[w][0]])
        print(f'== {nm}:单链均值 {100*ok.mean():.2f},oracle {100*ok.any(1).mean():.2f},简化多数票 {100*np.mean(mv):.2f}(对单链均值 +{100*(np.mean(mv)-ok.mean()):.2f})')
        print(f'   {"链":<9}{"单链":>7}{"一致率":>8}{"错时同错":>9}{"独有正解":>9}')
        for i in range(8):
            agr = np.mean([np.mean([row[i] is not None and row[i] == row[j] for row in sg]) for j in range(8) if j != i])
            coe = np.mean([np.mean(~ok[:, i] & ~ok[:, j]) / max(np.mean(~ok[:, i]), 1e-9) for j in range(8) if j != i])
            uniq = int(sum(ok[:, i] & (ok.sum(1) == 1)))
            print(f'   {SHORT[i]:<9}{100*ok[:, i].mean():>7.2f}{100*agr:>8.1f}{100*coe:>9.1f}{uniq:>9}')


if __name__ == '__main__':
    main()
