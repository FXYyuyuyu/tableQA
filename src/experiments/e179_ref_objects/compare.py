#!/usr/bin/env python3
"""e179:A5 / A5i / A6 / A6b 单链对照(train 排错用,dev 为主):首轮 / 追问、上一轮错后与对后的追问正确率、
与现役 8 链同错率、带内正确率,以及简化数票下替换 e055 / 作第 9 条的赢/输(描述)。"""
import os, sys
import numpy as np
from collections import Counter, defaultdict
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e164_flip_band', 'src/experiments/e147_train_mirror']
import anatomy as A
import flip_band as F

RUNS = {'A5': ('e178_opfirst_a5', 'e178d_opfirst_a5'), 'A5i': ('e178_opfirst_a5i', 'e178d_opfirst_a5i'),
        'A6': ('e179_opfirst_a6', 'e179d_opfirst_a6'), 'A6b': ('e179_opfirst_a6b', 'e179d_opfirst_a6b'), 'A7': ('e179_opfirst_a7', 'e179d_opfirst_a7')}

for split in ('train', 'dev'):
    if split == 'train':
        F.VARIANTS = {v: (t, 'e055首轮池', None) for v, (t, d) in RUNS.items()}
        keys, OK, SIG, FORM = F.load_train()
    else:
        F.VARIANTS = {v: ('x', 'e055首轮池', d) for v, (t, d) in RUNS.items()}
        keys, OK, SIG, FORM, avail = F.load_dev()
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
    print(f'  {"链":<6}{"单链":>7}{"首轮":>7}{"追问":>7}{"上轮错后":>9}{"上轮对后":>9}{"带内":>7}{"同错率":>7}   替换 e055 / 第 9 条(简化,赢/输)')
    for n in list(RUNS) + ['e055首轮池']:
        w = [k for k in uk if not OK[(n, (k[0], k[1] - 1))]]; r = [k for k in uk if OK[(n, (k[0], k[1] - 1))]]
        cos = []
        for b in A.NM:
            if b == n: continue
            ks = [k for k in keys if not OK[(n, k)] and not OK[(b, k)]]
            cos.append(100 * sum(SIG[(n, k)] is not None and SIG[(n, k)] == SIG[(b, k)] for k in ks) / max(len(ks), 1))
        line = f'  {n[:6]:<6}{m(n, keys):>7.2f}{m(n, fk):>7.2f}{m(n, uk):>7.2f}{m(n, w):>9.1f}{m(n, r):>9.1f}{m(n, B):>7.1f}{np.mean(cos):>7.1f}'
        if n in RUNS:
            co_by = {}
            for b in A.NM:
                ks = [k for k in keys if not OK[(n, k)] and not OK[(b, k)]]
                co_by[b] = 100 * sum(SIG[(n, k)] is not None and SIG[(n, k)] == SIG[(b, k)] for k in ks) / max(len(ks), 1)
            line += f'   同错率最高槽 {max(co_by, key=co_by.get)}({max(co_by.values()):.0f})'
            for pool in ([n if x == 'e055首轮池' else x for x in A.NM], list(A.NM) + [n]):
                nv = {k: F.vote(pool, k, OK, SIG, FORM) for k in keys}
                line += f'   {100*np.mean(list(nv.values())):.2f}({sum(nv[k] and not base[k] for k in keys)}/{sum(base[k] and not nv[k] for k in keys)}) IM {im(nv):.2f}'
        print(line)
