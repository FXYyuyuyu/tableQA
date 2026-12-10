"""e168-G2:"胜出簇写法数≥2"段的可赚轮,正解在胜出簇内(代表挑错,需区分原库同结果的写法)还是在别的簇。"""
import os, sys
from collections import Counter, defaultdict
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e163_first_error', 'src/experiments/e168_pandas_ref']
import anatomy as A
from blocs import load
import ref as RF
from gates import skel
bm = RF.bloc_map()
for split in ('train', 'dev'):
    keys, OK, SIG, FORM = load(split); _, META, SQL, _ = A.load(split)
    C = Counter()
    for k in keys:
        g = defaultdict(list)
        for n in A.NM:
            if SIG[(n, k)] is not None: g[SIG[(n, k)]].append(n)
        if len(g) < 1: continue
        best = max(g, key=lambda s: (len(g[s]), -min(A.NM.index(n) for n in g[s])))
        cnt = sorted((len(v) for v in g.values()), reverse=True)
        rep = max(g[best], key=lambda n: (FORM[(n, k)], -A.NM.index(n)))
        div = len({skel(SQL[(n, k)]) for n in g[best]})
        if OK[(rep, k)] or div < 2: continue
        region = '全票一致' if len(g) == 1 else ('可翻盘带' if cnt[0] - cnt[1] <= 1 else ('票差大·低独立' if len({bm[n] for n in g[best]}) <= 2 else '被信任区'))
        inside = any(OK[(n, k)] for n in g[best]); outside = any(OK[(n, k)] for s in g if s != best for n in g[s])
        C[(region, '正解在胜出簇内(代表挑错)' if inside else ('正解在别的簇' if outside else '池无正解'))] += 1
    print(f'## {split}:胜出簇写法数≥2 且数票错')
    for key, v in sorted(C.items()): print(f'  {key[0]:<8} {key[1]:<20} {v}')
