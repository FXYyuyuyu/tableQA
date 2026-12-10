#!/usr/bin/env python3
"""e336:当前部署(e335ng_s / e335ng_c,compare_h1 的 B 栏 = 部署提交 + H1b)逐轮 EX / TS,对 Rose 论文表 9 / 表 10。只读官方评测失败列表。"""
import json, re
from collections import defaultdict
O = 'src/experiments/e160_shape_values/out'
ROSE = {'sparc': {1: (86.5, 82.9), 2: (76.3, 69.2), 3: (71.9, 64.1), 4: (75.0, 68.2)},
        'cosql': {1: (78.8, 72.3), 2: (78.4, 71.8), 3: (77.0, 70.2), 4: (72.8, 67.5), 5: (68.2, 63.6)}}
for ds, tag, cache in (('sparc', 'e335ng_s', 'src/experiments/e081_contrastive/cache.jsonl'), ('cosql', 'e335ng_c', 'src/experiments/e220_cosql/cache_cosql.jsonl')):
    R = [json.loads(l) for l in open(cache)]
    fails = lambda p: {tuple(map(int, m)) for m in re.findall(r'EX fail\nid: (\d+)-(\d+)', open(p).read())}
    ts, ex = fails(f'{O}/dev_ts_{tag}_B.txt'), fails(f'{O}/dev_ex_{tag}_B.txt')
    acc = defaultdict(lambda: [0, 0, 0])
    for r in R:
        k = (int(r['dialog_id']), r['turn_id']); b = acc[min(r['turn_id'] + 1, 5)]
        b[0] += k not in ex; b[1] += k not in ts; b[2] += 1
    print(f'== {ds}:轮次(n) 本文 EX/TS | Rose EX/TS')
    for t in sorted(acc):
        a = acc[t]; rs = ROSE[ds].get(t)
        print(f'  轮 {t}{"+" if t == 5 else ""}({a[2]}) {100 * a[0] / a[2]:.1f}/{100 * a[1] / a[2]:.1f} | ' + (f'{rs[0]}/{rs[1]}' if rs else '—'))
