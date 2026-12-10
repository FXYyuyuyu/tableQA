#!/usr/bin/env python3
"""e179:A6 替换 e055 后 QM-TS 持平而 IM-TS +1.20,收益从哪来(dev,CPU)。
两份部署预测(各自叠加 H1b),逐轮 TS;按对话统计:整段 对→错 / 错→对,以及改变的轮落在"原本整段对 / 原本整段错"的对话中的分布。"""
import json, os, sys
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


def score(sqls):
    with ProcessPoolExecutor(max_workers=16) as ex:
        return list(ex.map(ts, [(s, r['gold'], r['db_id']) for s, r in zip(sqls, R)], chunksize=8))


def main(pa, pb, tag):
    A_, B_ = load(pa), load(pb); a, b = score(A_), score(B_)
    D = defaultdict(list)
    for q, r in enumerate(R): D[r['dialog_id']].append(q)
    c = Counter()
    for d, qs in D.items():
        da, db = all(a[q] for q in qs), all(b[q] for q in qs)
        ch = [q for q in qs if A_[q] != B_[q]]
        w = sum(b[q] and not a[q] for q in ch); l = sum(a[q] and not b[q] for q in ch)
        if not ch: continue
        kind = ('整段 错→对' if db and not da else '整段 对→错' if da and not db else '整段都对' if da else '整段都错')
        c[(kind, '段')] += 1; c[(kind, '赢')] += w; c[(kind, '输')] += l
        c[(kind, '首错轮被修')] += int(not da and any(b[q] and not a[q] for q in qs[:next((i for i, q in enumerate(qs) if not a[q]), 0) + 1]))
    print(f'## {tag}:QM-TS {100*sum(a)/len(a):.2f} → {100*sum(b)/len(b):.2f}')
    for kind in ('整段 错→对', '整段 对→错', '整段都错', '整段都对'):
        print(f'  {kind:<8} 对话 {c[(kind,"段")]:>3},其中改变的轮 赢 {c[(kind,"赢")]} / 输 {c[(kind,"输")]}')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3])
