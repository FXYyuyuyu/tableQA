#!/usr/bin/env python3
"""e334 步骤 3:池投票错轮(按胜者 vs gold 主类)上，各候选链答对数(及"其余现役链全错"的独对),看 witness 是否在 关系 / 聚合 / 条件 上带来新覆盖;
另报探查执行情况(正见证有行 / 空 / 报错 / 缺失)与本链对错的关系。用法:kinds.py <运行名> [...]"""
import json, os, sys
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from attrib import S, BASE, labeled, kinds, PRI, sig
from collections import defaultdict

runs0, tag0 = BASE['cosql']; A = labeled('cosql', runs0, tag0); W = [S.select(t, prune=False, use_route=False) for t in A]
by = defaultdict(dict)
for i, t in enumerate(A): by[t['did']][t['tid']] = i
prevg, prevp = {}, {}
for d, v in by.items():
    ks = sorted(v)
    for j, k in enumerate(ks): i = v[k]; prevg[i] = A[v[ks[j - 1]]]['gold'] if j else None; prevp[i] = W[v[ks[j - 1]]]['sql'] if j else None
prim = {i: min(kinds(W[i]['sql'], t['gold'], prevg[i], prevp[i]), key=PRI.index) for i, t in enumerate(A) if not W[i]['ok']}
tot = Counter(prim.values())
print('池错轮主类:', ' '.join(f'{k} {tot[k]}' for k in PRI if tot[k]))
for rn in sys.argv[1:]:
    X = [t['cands'][0] for t in labeled('cosql', [rn] * 8, 'e327_' + rn)]
    R = Counter(); U = Counter()
    for i, k in prim.items():
        if X[i]['ok']: R[k] += 1; U[k] += not any(o['ok'] for o in A[i]['cands'])
    print(f'{rn:16s} ' + ' '.join(f'{k} {R[k]}({U[k]})' for k in PRI if tot[k]))
    if 'witness' in rn:
        tr = {(str(t['dialog_id']), t['turn_id']): t['response'] for t in map(json.loads, open(f'src/runs/{rn}/traces.jsonl'))}
        f = lambda s: '缺失' if not s or '(no query)' in s else '报错' if '(error' in s else '空' if '; 0 rows' in s else '有行'
        st = Counter()
        for i, t in enumerate(A):
            r = tr.get((t['did'], t['tid']), '')
            pos, _, neg = next((l for l in r.split('\n') if 'POSITIVE records:' in l), '').partition('NEGATIVE records:')
            st[('正', f(pos), X[i]['ok'])] += 1; st[('反', f(neg), X[i]['ok'])] += 1
        for w in ('正', '反'):
            print(f'  {w}见证状态 × 本链对错:', ' '.join(f'{s} {st[(w, s, True)]}/{st[(w, s, True)] + st[(w, s, False)]}' for s in ('有行', '空', '报错', '缺失')))
