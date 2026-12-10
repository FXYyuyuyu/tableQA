#!/usr/bin/env python3
"""e176 dev(用户要求):A / B 单链(首轮/追问)、与其余链同错率、带内正确率、简化数票下按规则替换与作为第 9 条的赢/输(描述性)。"""
import os, sys
import numpy as np
from collections import Counter, defaultdict
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e164_flip_band', 'src/experiments/e147_train_mirror']
import anatomy as A
import flip_band as F
RULE = {'e176d_opfirst': 'e055首轮池', 'e175d_opsfirst': '链式改写v2', 'e176d_opfirst_a3': 'e057首轮池'}
F.VARIANTS = {v: ('x', h, v) for v, h in RULE.items()}
keys, OK, SIG, FORM, avail = F.load_dev()
def co(a, b):
    ks = [k for k in keys if not OK[(a, k)] and not OK[(b, k)]]
    return 100 * sum(SIG[(a, k)] is not None and SIG[(a, k)] == SIG[(b, k)] for k in ks) / max(len(ks), 1)
def im(ok):
    D = defaultdict(list)
    for k in keys: D[k[0]].append(k)
    return 100 * sum(all(ok[k] for k in ks) for ks in D.values()) / len(D)
base = {k: F.vote(A.NM, k, OK, SIG, FORM) for k in keys}
B = set()
for k in keys:
    c = Counter(SIG[(n, k)] for n in A.NM if SIG[(n, k)] is not None).most_common(2)
    if len(c) >= 2 and c[0][1] - c[1][1] <= 1: B.add(k)
m = lambda n, ks: 100 * np.mean([OK[(n, k)] for k in ks])
fk = [k for k in keys if k[1] == 0]; uk = [k for k in keys if k[1] > 0]
pool_co = np.mean([co(a, b) for i, a in enumerate(A.NM) for b in A.NM[i + 1:]])
print(f'dev 简化数票 {100*np.mean(list(base.values())):.2f} IM {im(base):.2f};池内平均同错率 {pool_co:.1f}%;带内 {len(B)} 轮')
for n in A.NM: print(f'  现有 {n:<12} 单链 {m(n, keys):.2f}(首轮 {m(n, fk):.2f} / 追问 {m(n, uk):.2f})带内 {m(n, B):.1f}')
for v, h in RULE.items():
    if v not in avail: print(f'{v} 未就绪'); continue
    cos = {n: co(v, n) for n in A.NM}
    print(f'\n## {v}:单链 {m(v, keys):.2f}(首轮 {m(v, fk):.2f} / 追问 {m(v, uk):.2f});带内 {m(v, B):.1f};平均同错率 {np.mean(list(cos.values())):.1f}(最高 {max(cos, key=cos.get)} {max(cos.values()):.0f})')
    for mode, pool in ((f'替换 {h}(规则)', [v if n == h else n for n in A.NM]), ('第 9 条', list(A.NM) + [v])):
        nv = {k: F.vote(pool, k, OK, SIG, FORM) for k in keys}
        w = sum(nv[k] and not base[k] for k in keys); l = sum(base[k] and not nv[k] for k in keys)
        print(f'  {mode:<22} 简化数票 {100*np.mean(list(nv.values())):.2f}({w}/{l}) 带内 {sum(nv[k] and not base[k] for k in B)}/{sum(base[k] and not nv[k] for k in B)} IM {im(nv):.2f}')
    print(f'  独有正解 {sum(OK[(v, k)] and not any(OK[(n, k)] for n in A.NM) for k in keys)}')
