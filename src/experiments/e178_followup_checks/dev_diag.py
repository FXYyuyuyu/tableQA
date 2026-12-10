#!/usr/bin/env python3
"""e178 dev 诊断(描述):A4 / A5 / A5i 单链、上一轮错后恢复率、带内正确率、同错率、简化数票(替换 e055 / 第 9 条);train 恢复率对照。"""
import os, sys
import numpy as np
from collections import Counter, defaultdict
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e164_flip_band', 'src/experiments/e147_train_mirror']
import anatomy as A
import flip_band as F
for split in ('train', 'dev'):
    if split == 'train':
        F.VARIANTS = {v: (rn, 'e055首轮池', None) for v, rn in (('A4', 'e177_opfirst_a4'), ('A5', 'e178_opfirst_a5'), ('A5i', 'e178_opfirst_a5i'))}
        keys, OK, SIG, FORM = F.load_train()
    else:
        F.VARIANTS = {v: ('x', 'e055首轮池', rn) for v, rn in (('A4', 'e177d_opfirst_a4'), ('A5', 'e178d_opfirst_a5'), ('A5i', 'e178d_opfirst_a5i'))}
        keys, OK, SIG, FORM, _ = F.load_dev()
    uk = [k for k in keys if k[1] > 0]; fk = [k for k in keys if k[1] == 0]
    B = set()
    for k in keys:
        c = Counter(SIG[(n, k)] for n in A.NM if SIG[(n, k)] is not None).most_common(2)
        if len(c) >= 2 and c[0][1] - c[1][1] <= 1: B.add(k)
    base = {k: F.vote(A.NM, k, OK, SIG, FORM) for k in keys}
    def im(ok):
        D = defaultdict(list)
        for k in keys: D[k[0]].append(k)
        return 100 * sum(all(ok[k] for k in ks) for ks in D.values()) / len(D)
    m = lambda n, ks: 100 * np.mean([OK[(n, k)] for k in ks])
    print(f'\n## {split}(简化数票 {100*np.mean(list(base.values())):.2f} / IM {im(base):.2f})')
    for n in ['A4', 'A5', 'A5i', 'e055首轮池', '链式改写v2']:
        w = [k for k in uk if not OK[(n, (k[0], k[1] - 1))]]
        cos = []
        for b in A.NM:
            if b == n: continue
            ks = [k for k in keys if not OK[(n, k)] and not OK[(b, k)]]
            cos.append(100 * sum(SIG[(n, k)] is not None and SIG[(n, k)] == SIG[(b, k)] for k in ks) / max(len(ks), 1))
        line = (f'  {n:<12} 单链 {m(n, keys):.2f}(首轮 {m(n, fk):.2f} / 追问 {m(n, uk):.2f});上一轮错后恢复 {m(n, w):.1f}%({len(w)});'
                f'带内 {m(n, B):.1f};同错率 {np.mean(cos):.1f}')
        if n in ('A4', 'A5', 'A5i'):
            for mode, pool in (('替换e055', [n if x == 'e055首轮池' else x for x in A.NM]), ('第9条', list(A.NM) + [n])):
                nv = {k: F.vote(pool, k, OK, SIG, FORM) for k in keys}
                line += f';{mode} {100*np.mean(list(nv.values())):.2f}({sum(nv[k] and not base[k] for k in keys)}/{sum(base[k] and not nv[k] for k in keys)}) IM {im(nv):.2f}'
        print(line)
