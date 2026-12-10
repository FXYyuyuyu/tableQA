#!/usr/bin/env python3
"""train 端到端模拟的逐票明细(只看 train):复用 calib_train.py 的定义,记录每一票,不另写 calib_train.json。"""
import os, json
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, 'calib_train.py'), encoding='utf-8').read()
anchor = "                per[name]['投给次簇' if v > 0 else '投给胜出'] += 1\n"
assert anchor in src
src = src.replace(anchor, anchor + "                LOGV.append(dict(di=di, j=j, name=name, v=v, cw=cw, cj=cj, sw=sw, q=q, w=sq[w], r2=sq[jj], prev=prev_sql, tier=tier, dec=sorted(dec)))\n")
src = src[:src.index("json.dump(dict(ON=dict(")]
import sys, types
mod = types.ModuleType('calib'); mod.__file__ = os.path.join(HERE, 'calib_train.py'); mod.LOGV = []
sys.modules['calib'] = mod; g = mod.__dict__
exec(compile(src, 'calib', 'exec'), g)
L = g['LOGV']
from collections import Counter
print('\n逐票:信号 × 投向 × 决定性对错')
c = Counter((x['name'], '投次簇' if x['v'] > 0 else '投胜出', '非决定性' if x['cw'] == x['cj'] else ('投对' if (x['v'] > 0) == x['cj'] else '投错')) for x in L)
for k in sorted(c): print(' ', k, c[k])
for x in L:
    if x['v'] > 0 and x['cw'] != x['cj']:
        print('\n---', x['name'], '投对' if x['cj'] else '投错', '| 改选' if x['sw'] else '| 未改选(有冲突票)')
        print('  Q:', x['q']); print('  前:', x['prev']); print('  胜:', x['w']); print('  次:', x['r2'])
json.dump(L, open(os.path.join(HERE, 'diag_train.json'), 'w'), ensure_ascii=False, indent=1)
