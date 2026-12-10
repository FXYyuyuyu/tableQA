#!/usr/bin/env python3
"""e170 train 镜像:e057 槽各分工变体的单链(首轮/追问)与替换入池赢/输、可翻盘带净、IM。"""
import os, sys
import numpy as np
from collections import Counter, defaultdict
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e164_flip_band', 'src/experiments/e147_train_mirror']
import anatomy as A
import flip_band as F
V = {'全加形状(e160)': 'e160_shape', '首轮取值+追问形状(e161)': 'e161_split', '首轮形状+追问取值(e170,用户)': 'e170_shapefirst_vhfollow',
     '只追问形状(e170b)': 'e170b_shapefollow'}
F.VARIANTS = {v: (rn, 'e057首轮池', None) for v, rn in V.items()
              if os.path.exists(f'src/runs/{rn}/traces.jsonl') and sum(1 for _ in open(f'src/runs/{rn}/traces.jsonl')) >= 1233}
keys, OK, SIG, FORM = F.load_train()
T = lambda k: '首轮' if k[1] == 0 else '追问'
def im(ok):
    D = defaultdict(list)
    for k in keys: D[k[0]].append(k)
    return 100 * sum(all(ok[k] for k in ks) for ks in D.values()) / len(D)
base = {k: F.vote(A.NM, k, OK, SIG, FORM) for k in keys}
B = set()
for k in keys:
    c = Counter(SIG[(n, k)] for n in A.NM if SIG[(n, k)] is not None).most_common(2)
    if len(c) >= 2 and c[0][1] - c[1][1] <= 1: B.add(k)
h = 'e057首轮池'
fk = [k for k in keys if T(k) == '首轮']; uk = [k for k in keys if T(k) == '追问']
m = lambda n, ks: 100 * np.mean([OK[(n, k)] for k in ks])
print(f'基准池 QM {100*np.mean(list(base.values())):.2f} / IM {im(base):.2f};原链 e057 {m(h, keys):.2f}(首轮 {m(h, fk):.2f} / 追问 {m(h, uk):.2f})')
for v in F.VARIANTS:
    pool = [v if n == h else n for n in A.NM]
    nv = {k: F.vote(pool, k, OK, SIG, FORM) for k in keys}
    w = lambda ks: (sum(nv[k] and not base[k] for k in ks), sum(base[k] and not nv[k] for k in ks))
    print(f'  {v:<26} 单链 {m(v, keys):.2f}(首轮 {m(v, fk):.2f} / 追问 {m(v, uk):.2f})  入池 QM {100*np.mean(list(nv.values())):.2f} IM {im(nv):.2f}'
          f'  赢/输 首轮 {w(fk)} 追问 {w(uk)} 带内 {w(B)}')
