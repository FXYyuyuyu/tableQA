#!/usr/bin/env python3
"""e316 按轮次分层 + IM 置信区间(零 GPU):对一份 dev 提交(pred.sql 格式)按官方 TS 判对(first_error.ts,与 sel.jdev 同口径),
报第 1 / 2 / 3 / ≥4 轮 QM-TS、IM-TS,以及对话级 bootstrap(2000 次)的 IM-TS / QM-TS 95% 区间;给出 Rose 值是否落在区间内。
用法:strata.py <pred.sql> <标签> [CACHE(对话结构,默认 SParC e081 cache)] [Rose IM-TS] [Rose QM-TS]"""
import json, os, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
os.chdir(REPO); sys.path[:0] = [REPO, 'src', 'src/experiments/e163_first_error']
from mtsql.common import bootstrap_paths; bootstrap_paths()


def ts(a):
    from first_error import ts as _ts
    try: return bool(_ts(a))
    except Exception: return False


def main():
    pred, lab = sys.argv[1], sys.argv[2]
    R = [json.loads(l) for l in open(sys.argv[3] if len(sys.argv) > 3 else 'src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
    rose_im = float(sys.argv[4]) if len(sys.argv) > 4 else None; rose_qm = float(sys.argv[5]) if len(sys.argv) > 5 else None
    by = defaultdict(dict)
    for r in R: by[int(r['dialog_id'])][r['turn_id']] = None
    it = iter([l.rstrip('\n') for l in open(pred, encoding='utf-8')]); sq = []
    for i in range(max(by) + 1):
        if i > 0: next(it)
        for j in sorted(by.get(i, {})): sq.append(next(it))
    with ProcessPoolExecutor(16) as ex: ok = np.array(list(ex.map(ts, [(s, r['gold'], r['db_id']) for s, r in zip(sq, R)], chunksize=16)))
    tid = np.array([r['turn_id'] for r in R]); did = np.array([int(r['dialog_id']) for r in R])
    D = defaultdict(list)
    for q in range(len(R)): D[did[q]].append(q)
    dl = sorted(D); im = np.array([ok[D[d]].all() for d in dl]); per = {d: (ok[D[d]].sum(), len(D[d])) for d in dl}
    rng = np.random.RandomState(0); bim, bqm = [], []
    for _ in range(2000):
        s = rng.choice(len(dl), len(dl), replace=True)
        bim.append(100 * im[s].mean()); bqm.append(100 * sum(per[dl[x]][0] for x in s) / sum(per[dl[x]][1] for x in s))
    lo, hi = np.percentile(bim, [2.5, 97.5]); lq, hq = np.percentile(bqm, [2.5, 97.5])
    turns = ' '.join(f'第{k + 1}轮 {100 * ok[tid == k].mean():.1f}(n={int((tid == k).sum())})' for k in range(3)) + f' 第≥4轮 {100 * ok[tid >= 3].mean():.1f}(n={int((tid >= 3).sum())})'
    print(f'{lab}:QM-TS {100 * ok.mean():.2f} [{lq:.2f}, {hq:.2f}]  IM-TS {100 * im.mean():.2f} [{lo:.2f}, {hi:.2f}]  | {turns}')
    if rose_im is not None: print(f'   Rose IM-TS {rose_im:.2f} {"在" if lo <= rose_im <= hi else "不在"} 95% 区间内;Rose QM-TS {rose_qm:.2f} {"在" if lq <= rose_qm <= hq else "不在"} 区间内')


if __name__ == '__main__':
    main()
