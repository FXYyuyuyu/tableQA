#!/usr/bin/env python3
"""e291 IM 差距的来源:错误在对话内的集中程度。对部署预测(叠加 H1b)按轮算官方测试库口径对错,
报 每段错轮数分布、错段平均错轮数;零模型 = 同一轮次位置内把对错标签在对话间随机置换(保持各轮次正确率),得"错误互相独立"时的 IM。
用法:conc.py <pred.sql> [<pred.sql> ...]"""
import json, os, sys
import numpy as np
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e158_calibration_hints', 'src/experiments/e163_first_error']
from mtsql.common import bootstrap_paths; bootstrap_paths()
from h1_rule import rewrite as h1b
from first_error import ts
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
by = defaultdict(dict)
for r in R: by[int(r['dialog_id'])][r['turn_id']] = None


def load(p):
    lines = [l.rstrip('\n') for l in open(p, encoding='utf-8')]; it = iter(lines); out = []
    for i in range(max(by) + 1):
        if i > 0: next(it)
        for j in sorted(by.get(i, {})): out.append(next(it))
    return [h1b(s, r['question'], True) or s for s, r in zip(out, R)]


def main():
    D = defaultdict(list)
    for q, r in enumerate(R): D[r['dialog_id']].append(q)
    for p in sys.argv[1:]:
        with ProcessPoolExecutor(16) as ex: ok = np.array(list(ex.map(ts, [(s, r['gold'], r['db_id']) for s, r in zip(load(p), R)], chunksize=8)), bool)
        nw = np.array([sum(not ok[q] for q in qs) for qs in D.values()])
        im = (nw == 0).mean(); qm = ok.mean()
        rng = np.random.default_rng(0); pos = np.array([R[q]['turn_id'] for q in range(len(R))]); sims = []
        for _ in range(2000):
            o2 = ok.copy()
            for k in np.unique(pos):
                ix = np.where(pos == k)[0]; o2[ix] = ok[rng.permutation(ix)]
            sims.append(np.mean([all(o2[q] for q in qs) for qs in D.values()]))
        L = np.array([len(qs) for qs in D.values()])
        print(f'{os.path.basename(p)}: QM-TS {100*qm:.2f} IM-TS {100*im:.2f};错段 {int((nw>0).sum())},错段平均错轮 {nw[nw>0].mean():.2f};'
              f'零模型(各轮独立)IM {100*np.mean(sims):.2f} ± {100*np.std(sims):.2f} ⇒ 实测比独立高 {100*(im-np.mean(sims)):+.2f}')
        print('   每段错轮数分布', dict(sorted(Counter(nw.tolist()).items())))
        f1 = np.array([ok[qs[0]] for qs in D.values()]); rest = np.array([all(ok[q] for q in qs[1:]) for qs in D.values()])
        print(f'   P(首轮对) {100*f1.mean():.2f};P(其余全对 | 首轮对) {100*rest[f1].mean():.2f};P(其余全对 | 首轮错) {100*rest[~f1].mean():.2f}')
        for lo, hi in ((1, 2), (3, 3), (4, 4), (5, 99)):
            m = (L >= lo) & (L <= hi)
            print(f'   长度 {lo}-{hi if hi < 99 else "+"}:{m.sum()} 段,IM {100*(nw[m]==0).mean():.2f},逐轮 {100*np.mean([ok[q] for qs, mm in zip(D.values(), m) if mm for q in qs]):.2f}')


if __name__ == '__main__':
    main()
