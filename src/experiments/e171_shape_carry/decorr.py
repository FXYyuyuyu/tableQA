#!/usr/bin/env python3
"""用户第 1 点检验:e170(首轮形状 + 追问取值)换 e057 槽后单链不变、池变好——换下来的答案是否系统性落在"多数票答错"的轮?
dev(TS 标签 + 原库执行簇)。对每个变体 v(替换 e057):
  改动轮按"基准数票对/错"分;在"基准数票错"轮上,v 是否加入了正解簇(对→可助选择);在"基准数票对"轮上,v 是否离开正解簇;
  以及 v 与其余 7 链的同错率(都错时给出同一错答案)对比原链。"""
import json, os, sys
from collections import Counter, defaultdict
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e164_flip_band']
import anatomy as A
import flip_band as F
F.VARIANTS = {'全加形状': ('e160_shape', 'e057首轮池', 'e160d_shape'), '首轮形状+追问取值': ('x', 'e057首轮池', 'e170d_shapefirst_vhfollow'),
              '只追问形状': ('x', 'e057首轮池', 'e170bd_shapefollow')}
keys, OK, SIG, FORM, avail = F.load_dev()
h = 'e057首轮池'; others = [n for n in A.NM if n != h]
base = {k: F.vote(A.NM, k, OK, SIG, FORM) for k in keys}
def coerr(n):
    ks = [(k, m) for k in keys for m in others if not OK[(n, k)] and not OK[(m, k)]]
    return 100 * sum(SIG[(n, k)] is not None and SIG[(n, k)] == SIG[(m, k)] for k, m in ks) / max(len(ks), 1)
print(f'原链 e057:与其余 7 链同错率 {coerr(h):.1f}%')
for v in avail:
    c = Counter()
    for k in keys:
        if SIG[(v, k)] == SIG[(h, k)]: continue
        c['答案改变'] += 1
        tag = '基准对' if base[k] else '基准错'
        c[f'{tag}·改变'] += 1
        if OK[(v, k)] and not OK[(h, k)]: c[f'{tag}·变对'] += 1
        if OK[(h, k)] and not OK[(v, k)]: c[f'{tag}·变错'] += 1
        if not OK[(v, k)] and not OK[(h, k)]:
            joins_major = SIG[(v, k)] == Counter(SIG[(m, k)] for m in others if SIG[(m, k)] is not None).most_common(1)[0][0] if any(SIG[(m, k)] for m in others) else False
            c[f'{tag}·错换错·{"并入多数错簇" if joins_major else "离开多数错簇"}'] += 1
    pool = [v if n == h else n for n in A.NM]
    nv = {k: F.vote(pool, k, OK, SIG, FORM) for k in keys}
    w = sum(nv[k] and not base[k] for k in keys); l = sum(base[k] and not nv[k] for k in keys)
    print(f'\n## {v}:同错率 {coerr(v):.1f}%;简化数票 赢 {w} / 输 {l}')
    for key in sorted(c): print(f'  {key:<26} {c[key]}')
