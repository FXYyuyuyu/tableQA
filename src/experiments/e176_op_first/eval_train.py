#!/usr/bin/env python3
"""e176 train:两种"先定操作"链(A e176_opfirst / B e175_opsfirst)的单链、同错率、带内正确率、按规则替换与第 9 条入池。"""
import os, sys
import numpy as np
from collections import Counter, defaultdict
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e164_flip_band', 'src/experiments/e147_train_mirror']
import anatomy as A
import flip_band as F
V = {rn: rn for rn in sys.argv[1:]} or {'e176_opfirst': 'e176_opfirst'}
F.VARIANTS = {v: (rn, A.NM[0], None) for v, rn in V.items()}
keys, OK, SIG, FORM = F.load_train()
def im(ok):
    D = defaultdict(list)
    for k in keys: D[k[0]].append(k)
    return 100 * sum(all(ok[k] for k in ks) for ks in D.values()) / len(D)
def co(a, b):
    ks = [k for k in keys if not OK[(a, k)] and not OK[(b, k)]]
    return 100 * sum(SIG[(a, k)] is not None and SIG[(a, k)] == SIG[(b, k)] for k in ks) / max(len(ks), 1)
base = {k: F.vote(A.NM, k, OK, SIG, FORM) for k in keys}
B = set()
for k in keys:
    c = Counter(SIG[(n, k)] for n in A.NM if SIG[(n, k)] is not None).most_common(2)
    if len(c) >= 2 and c[0][1] - c[1][1] <= 1: B.add(k)
pool_co = np.mean([co(a, b) for i, a in enumerate(A.NM) for b in A.NM[i + 1:]])
m = lambda n, ks: 100 * np.mean([OK[(n, k)] for k in ks])
fk = [k for k in keys if k[1] == 0]; uk = [k for k in keys if k[1] > 0]
print(f'基准池 QM {100*np.mean(list(base.values())):.2f} IM {im(base):.2f};池内两两平均同错率 {pool_co:.1f}%;带内 {len(B)} 轮')
for n in A.NM: print(f'  现有 {n:<12} 单链 {m(n, keys):.2f} 带内 {m(n, B):.1f}')
for v in V:
    cos = {n: co(v, n) for n in A.NM}; tgt = max(cos, key=cos.get)
    print(f'\n## {v}:单链 {m(v, keys):.2f}(首轮 {m(v, fk):.2f} / 追问 {m(v, uk):.2f});带内 {m(v, B):.1f}')
    print('  与各链同错率:' + ' '.join(f'{n} {x:.0f}' for n, x in cos.items()) + f';平均 {np.mean(list(cos.values())):.1f}(池内 {pool_co:.1f})')
    for mode, pool in ((f'替换最冗余槽 {tgt}', [v if n == tgt else n for n in A.NM]), ('第 9 条', list(A.NM) + [v])):
        nv = {k: F.vote(pool, k, OK, SIG, FORM) for k in keys}
        w = sum(nv[k] and not base[k] for k in keys); l = sum(base[k] and not nv[k] for k in keys)
        wb = sum(nv[k] and not base[k] for k in B); lb = sum(base[k] and not nv[k] for k in B)
        print(f'  {mode:<24} QM {100*np.mean(list(nv.values())):.2f}({w}/{l})  带内 {wb}/{lb}  IM {im(nv):.2f}')
    unique = sum(OK[(v, k)] and not any(OK[(n, k)] for n in A.NM) for k in keys)
    print(f'  独有正解(8 链都错而它对){unique}')
