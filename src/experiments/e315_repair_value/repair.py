#!/usr/bin/env python3
"""e315 数据库为依据的修复(R1 连接 / R2 取值 / R4 恒空反连接)在冻结配置上的贡献(零 GPU):
同一池、同一套选择(不剪枝、空结果回退、簇内写法先验、路由),候选用原始 SQL vs 修复后 SQL,报 QM / 首轮 / 整段 与 赢 / 输。
train = 现役 e247t5(与冻结配置同构),自造测试库口径;dev = e313b 冻结池,官方口径。"""
import os, sys
import numpy as np
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
sys.path[:0] = [REPO, os.path.join(REPO, 'src'), os.path.join(REPO, 'src/experiments/e273_select_train'), os.path.join(REPO, 'src/experiments/e289_new_chains'),
                os.path.join(REPO, 'src/experiments/e163_first_error'), os.path.join(REPO, 'src/experiments/e278_train_testsuite')]
FROZEN_DEV = ['e313b_e215d_e055fp_lessonfirst', 'e313b_e139_plan2', 'e313b_e139_edit', 'e313b_e224d_e170_fix', 'e313b_e139_e005', 'e313b_e179d_opfirst_a7',
              'e313b_e142_chainrw_bankv2', 'e313b_e312d_p7']


def jt(a):
    import tsjudge as TJ
    TJ.SUITE = os.path.join(REPO, 'src/experiments/e278_train_testsuite/suite_train')
    return a, TJ.judge(a)[1][1]


def jd(a):
    from first_error import ts
    return a, bool(ts(a))


def main():
    import sel as S
    import eval_slot as ES
    for sp in ('train', 'dev'):
        T = ES.label(S.prepare('train')) if sp == 'train' else S.prepare('dev', 'src/runs/e140_route_det/traces.jsonl', runs=FROZEN_DEV, tag='e313b')
        fix = [S.select(t, prune=False) for t in T]
        raw = []
        for t in T:
            t2 = dict(t); t2['cands'] = [dict(c, sql=c['raw'], r4=False) for c in t['cands']]
            if t.get('route') and t['route'].get('sql'): t2['route'] = dict(t['route'], sql=t['route']['raw'], r4=False)
            raw.append(S.select(t2, prune=False))
        jobs = sorted({(c['sql'] or '', t['gold'], t['db']) for c, t in zip(raw, T)})
        with ProcessPoolExecutor(8) as ex: OK = dict(ex.map(jt if sp == 'train' else jd, jobs, chunksize=8))
        qr = [bool(c['sql']) and OK[(c['sql'] or '', t['gold'], t['db'])] for c, t in zip(raw, T)]
        qf = [c['ok'] for c in fix]
        D = defaultdict(list)
        for i, t in enumerate(T): D[t['did']].append(i)
        f1 = [i for i, t in enumerate(T) if t['tid'] == 0]
        stat = lambda q: (100 * np.mean(q), 100 * np.mean([q[i] for i in f1]), 100 * np.mean([all(q[i] for i in v) for v in D.values()]))
        a, b = stat(qr), stat(qf)
        print(f'== {sp}:不修复 QM {a[0]:.2f} 首轮 {a[1]:.2f} 整段 {a[2]:.2f} → 修复 QM {b[0]:.2f} 首轮 {b[1]:.2f} 整段 {b[2]:.2f}'
              f'(Δ {b[0]-a[0]:+.2f} / {b[2]-a[2]:+.2f});赢/输 {sum(y and not x for x, y in zip(qr, qf))}/{sum(x and not y for x, y in zip(qr, qf))}', flush=True)


if __name__ == '__main__':
    main()
