#!/usr/bin/env python3
"""e179 单链诊断:A5 / A5i / A6 / A6b 的单链、首轮 / 追问、上一轮错后恢复 / 上一轮对后保持、带内、同错率(train + dev)。"""
import os, sys
import numpy as np
from collections import Counter
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e164_flip_band', 'src/experiments/e147_train_mirror']
import anatomy as A
import flip_band as F
V = {'A5': ('e178_opfirst_a5', 'e178d_opfirst_a5'), 'A5i': ('e178_opfirst_a5i', 'e178d_opfirst_a5i'),
     'A6': ('e179_opfirst_a6', 'e179d_opfirst_a6'), 'A6b': ('e179_opfirst_a6b', 'e179d_opfirst_a6b')}
for split in ('train', 'dev'):
    if split == 'train':
        F.VARIANTS = {v: (tr, 'e055首轮池', None) for v, (tr, _) in V.items()}; keys, OK, SIG, FORM = F.load_train()
    else:
        F.VARIANTS = {v: ('x', 'e055首轮池', dv) for v, (_, dv) in V.items()}; keys, OK, SIG, FORM, _ = F.load_dev()
    uk = [k for k in keys if k[1] > 0]; fk = [k for k in keys if k[1] == 0]
    B = set()
    for k in keys:
        c = Counter(SIG[(n, k)] for n in A.NM if SIG[(n, k)] is not None).most_common(2)
        if len(c) >= 2 and c[0][1] - c[1][1] <= 1: B.add(k)
    m = lambda n, ks: 100 * np.mean([OK[(n, k)] for k in ks])
    print(f'\n## {split}')
    for n in list(V) + ['e055首轮池']:
        w = [k for k in uk if not OK[(n, (k[0], k[1] - 1))]]; r = [k for k in uk if OK[(n, (k[0], k[1] - 1))]]
        cos = []
        for b in A.NM:
            if b == n: continue
            ks = [k for k in keys if not OK[(n, k)] and not OK[(b, k)]]
            cos.append(100 * sum(SIG[(n, k)] is not None and SIG[(n, k)] == SIG[(b, k)] for k in ks) / max(len(ks), 1))
        print(f'  {n:<10} 单链 {m(n, keys):.2f}(首轮 {m(n, fk):.2f} / 追问 {m(n, uk):.2f});上一轮错后 {m(n, w):.1f}%({len(w)})/ 上一轮对后 {m(n, r):.1f}%;带内 {m(n, B):.1f};同错率 {np.mean(cos):.1f}')
