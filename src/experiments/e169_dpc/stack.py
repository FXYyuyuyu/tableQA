#!/usr/bin/env python3
"""e169 dev:把 DPC 改判(BS-F1(B) > BS-F1(A))的轮,在现役部署预测上替换为 B 的 SQL,写 pred_e169_B.sql;
之后用 compare_h1.py 报官方六指标与四门。可选参数 X / W 只替换一类(诊断用,不作放行依据)。"""
import json, sys
from collections import defaultdict
only = sys.argv[1] if len(sys.argv) > 1 else ''
B = {(tuple(x['key']), x['kind']): x for x in json.load(open('src/experiments/e169_dpc/duels_dev.json')) if x['ok']}
E = json.load(open('src/experiments/e169_dpc/eval_dev.json'))
REPL = {}
for r in E:
    if r['switch'] and (not only or r['kind'] == only):
        REPL[(str(r['key'][0]), int(r['key'][1]))] = B[(tuple(r['key']), r['kind'])]['sb']
Rc = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
by = defaultdict(dict)
for r in Rc: by[int(r['dialog_id'])][r['turn_id']] = None
lines = [l.rstrip('\n') for l in open('src/experiments/e160_shape_values/out/pred_e160_A.sql', encoding='utf-8')]
it = iter(lines); out = []
for i in range(max(by) + 1):
    if i > 0: next(it); out.append('')
    for j in sorted(by.get(i, {})):
        s = next(it); out.append(REPL.get((str(i), j), s))
p = f'src/experiments/e169_dpc/pred_e169_{only or "B"}.sql'
open(p, 'w', encoding='utf-8').write('\n'.join(out) + '\n')
print(f'替换 {len(REPL)} 轮 → {p}')
