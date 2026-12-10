#!/usr/bin/env python3
"""e182:两份部署预测(各自叠加 H1b)在 dev 上的对话级 IM-TS 差:整段 错→对 / 对→错 段数 + 对话 bootstrap P(ΔIM>0)。
用法:python im_boot.py <predA> <predB> <tag>"""
import json, os, sys
import numpy as np
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e158_calibration_hints', 'src/experiments/e163_first_error']
from mtsql.common import bootstrap_paths; bootstrap_paths()
from h1_rule import rewrite as h1b
from first_error import ts
DS = os.environ.get('DS', 'sparc')                     # e220
R = [json.loads(l) for l in open(os.environ.get('CACHE', 'src/experiments/e081_contrastive/cache.jsonl'), encoding='utf-8')]
by = defaultdict(dict)
for r in R: by[int(r['dialog_id'])][r['turn_id']] = None


def load(p):
    lines = [l.rstrip('\n') for l in open(p, encoding='utf-8')]; it = iter(lines); out = []
    for i in range(max(by) + 1):
        if i > 0: next(it)
        for j in sorted(by.get(i, {})): out.append(next(it))
    return [h1b(s, r['question'], True) or s for s, r in zip(out, R)]


def score(sqls):
    with ProcessPoolExecutor(max_workers=16) as ex:
        return list(ex.map(ts, [(s, r['gold'], r['db_id']) for s, r in zip(sqls, R)], chunksize=8))


a, b = score(load(sys.argv[1])), score(load(sys.argv[2]))
D = defaultdict(list)
for q, r in enumerate(R): D[r['dialog_id']].append(q)
da = np.array([all(a[q] for q in qs) for qs in D.values()], int); db = np.array([all(b[q] for q in qs) for qs in D.values()], int)
diff = db - da
rng = np.random.default_rng(0); n = len(diff)
boot = np.array([diff[rng.integers(0, n, n)].mean() for _ in range(10000)])
print(f'{sys.argv[3]}:IM-TS {100*da.mean():.2f} → {100*db.mean():.2f}(Δ {100*diff.mean():+.2f});整段 错→对 {int((diff==1).sum())} / 对→错 {int((diff==-1).sum())};'
      f'95%CI [{100*np.percentile(boot,2.5):+.2f},{100*np.percentile(boot,97.5):+.2f}];P(ΔIM>0)={100*(boot>0).mean():.1f}%')
