#!/usr/bin/env python3
"""e337 第二部分(精确选择版):train 设计 → dev 确认的 7 链搭配。投票 = fastsel(与 S.select 四划分逐轮一致)。只用 train/dev 按配置配对的运行(match.py)。
准则同 combo.py(C1–C8,在 train 上构造),在 dev 上用同一批配置评;另报随机组合的 train↔dev 排名相关(组合优劣能否跨划分)。
最终对选中组合用复刻栈 S.select 核对(代理投票只用于搜索)。用法:xsplit.py <sparc|cosql>"""
import os, sys, json, pickle, random, itertools
import numpy as np
sys.path.insert(0, 'src/experiments/e337_dynamic_pool'); import fastsel
from collections import defaultdict
os.environ.update(UGROUND='1', IXPREF='1', NOJ2='1', NOR4PREF='1')
ds = sys.argv[1]
M = json.load(open(f'src/experiments/e337_dynamic_pool/match_{ds}.json'))
TR, DV = list(M), [M[r] for r in M]


class Split:
    def __init__(s, sp, runs):
        L = pickle.load(open(f'src/experiments/e337_dynamic_pool/lib_{ds}_{sp}.pkl', 'rb'))
        ix = [L['runs'].index(r) for r in runs]
        s.OK = np.array([L['ok'][k] for k in ix], bool)
        Fe = pickle.load(open(f'src/experiments/e337_dynamic_pool/feat_{ds}_{sp}.pkl', 'rb')); assert Fe['runs'] == runs
        s.F = Fe['F']
        ids = {}
        s.SID = np.array([[(-1 if x is None else ids.setdefault((i, x), len(ids))) for i, x in enumerate(L['sig'][k])] for k in ix], np.int64)
        s.META = L['meta']; s.DID = [m[0] for m in L['meta']]; s.N = s.OK.shape[1]; s.sp = sp
        s.acc = s.OK.mean(1)
        W = ~s.OK; S_ = s.SID
        s.both = (W[:, None, :] & W[None, :, :]).mean(2)
        s.same = (W[:, None, :] & W[None, :, :] & (S_[:, None, :] == S_[None, :, :]) & (S_[:, None, :] >= 0)).mean(2)
        s.AG = ((S_[:, None, :] == S_[None, :, :]) & (S_[:, None, :] >= 0)).mean(2)

    def vote(s, sub):
        F, O = s.F, s.OK
        return np.array([fastsel.select([(F[k][i], O[k, i]) for k in sub]) for i in range(s.N)])

    def im(s, okv):
        G = defaultdict(lambda: True)
        for o, d in zip(okv, s.DID): G[d] &= bool(o)
        return 100 * np.mean(list(G.values()))


A, B = Split('train', TR), Split('dev', DV); K = len(TR); DEP = list(range(7))
print(f'##### {ds}:配对配置 {K} 条;train {A.N} 轮 / dev {B.N} 轮', flush=True)
print(f'  单链 train↔dev 相关 r={np.corrcoef(A.acc, B.acc)[0, 1]:.2f};两两同错 r={np.corrcoef(A.both[np.triu_indices(K, 1)], B.both[np.triu_indices(K, 1)])[0, 1]:.2f};'
      f'错同答 r={np.corrcoef(A.same[np.triu_indices(K, 1)], B.same[np.triu_indices(K, 1)])[0, 1]:.2f}', flush=True)


def build(X, crit):
    acc = X.acc; pool = range(K)
    if crit == 'C0': return DEP
    if crit == 'C1': return sorted(pool, key=lambda k: -acc[k])[:7]
    if crit == 'C7':
        fam = {k: DEP[int(np.argmax(X.AG[k, DEP]))] for k in pool}
        return [max([k for k in pool if fam[k] == d], key=lambda k: acc[k]) for d in DEP]
    if crit == 'C6':
        from scipy.cluster.hierarchy import linkage, fcluster
        from scipy.spatial.distance import squareform
        D_ = 1 - X.AG; np.fill_diagonal(D_, 0)
        lab = fcluster(linkage(squareform(D_, checks=False), 'average'), 15, 'maxclust')
        reps = [max([k for k in pool if lab[k] == c], key=lambda k: acc[k]) for c in set(lab)]
        sub = [max(reps, key=lambda k: acc[k])]
        while len(sub) < 7: sub.append(max([k for k in reps if k not in sub], key=lambda k: X.vote(sorted(sub + [k], key=lambda q: -acc[q])).mean()))
        return sorted(sub, key=lambda q: -acc[q])
    if crit == 'C8':
        sub = list(DEP); cur = X.vote(sub).mean()
        for _ in range(3):
            best = (cur + 0.0025, None)
            for j in range(7):
                for k in pool:
                    if k in sub: continue
                    t = sub[:j] + [k] + sub[j + 1:]; v = X.vote(t).mean()
                    if v > best[0]: best = (v, t)
            if best[1] is None: break
            cur, sub = best
        return sub
    sub = [max(pool, key=lambda k: acc[k])]
    srt = lambda u: sorted(u, key=lambda k: -acc[k])
    while len(sub) < 7:
        rest = [k for k in pool if k not in sub]
        if crit == 'C2': f = lambda k: X.OK[sub + [k]].any(0).mean() + 1e-6 * acc[k]
        elif crit == 'C3': f = lambda k: -X.both[k, sub].mean()
        elif crit == 'C4': f = lambda k: -X.same[k, sub].mean() + 1e-6 * acc[k]
        else: f = lambda k: X.vote(srt(sub + [k])).mean() + 1e-6 * acc[k]
        sub.append(max(rest, key=f))
    return srt(sub)


NAME = dict(C0='现役 7 链', C1='单链最强 7', C2='最大覆盖', C3='最小同错', C4='最小错同答', C5='最大投票(直接)', C6='聚类家族+投票', C7='现役家族换最强', C8='现役局部换槽')
iu = np.triu_indices(7, 1)
desc = lambda X, sub: (f'单链均 {100 * X.acc[sub].mean():.1f} 同错 {100 * X.both[np.ix_(sub, sub)][iu].mean():.1f} '
                       f'错同答 {100 * X.same[np.ix_(sub, sub)][iu].mean():.1f} pass@7 {100 * X.OK[sub].any(0).mean():.2f}')
v0a, v0b = A.vote(DEP), B.vote(DEP)
print('  准则(train 设计)    train 代理 QM/IM Δ          dev 代理 QM/IM Δ          dev 组合描述 / 选中配置', flush=True)
CH = {}
for c in NAME:
    sub = build(A, c); CH[c] = sub; va, vb = A.vote(sub), B.vote(sub)
    wl = f'(轮 {int((vb & ~v0b).sum())}/{int((v0b & ~vb).sum())})'
    print(f'  {c} {NAME[c]:10s} {100 * (va.mean() - v0a.mean()):+.2f}/{A.im(va) - A.im(v0a):+.2f}   →  {100 * (vb.mean() - v0b.mean()):+.2f}/{B.im(vb) - B.im(v0b):+.2f}{wl}'
          f'  | {desc(B, sub)} | {[DV[k] for k in sub if k not in DEP]} 替换 {[DV[k] for k in DEP if k not in sub]}', flush=True)

# 随机组合:train 质量能否预测 dev 质量
rng = random.Random(0); X = []
for _ in range(int(os.environ.get('NRAND', 600))):
    sub = sorted(rng.sample(range(K), 7), key=lambda k: -A.acc[k]); X.append((A.vote(sub).mean(), B.vote(sub).mean(), A.im(A.vote(sub)), B.im(B.vote(sub))))
X = np.array(X)
print(f'  随机组合:QM train↔dev r={np.corrcoef(X[:, 0], X[:, 1])[0, 1]:.2f},IM r={np.corrcoef(X[:, 2], X[:, 3])[0, 1]:.2f};'
      f'现役百分位 train {100 * (X[:, 0] < v0a.mean()).mean():.0f} / dev {100 * (X[:, 1] < v0b.mean()).mean():.0f};'
      f'train 前 5% 组合在 dev 的平均 Δ {100 * (X[X[:, 0] >= np.quantile(X[:, 0], .95), 1].mean() - v0b.mean()):+.2f}', flush=True)
# 每个现役槽的留一价值(train / dev):说明各槽存在理由
print('  现役槽留一 Δ QM/IM(train | dev):' + ' '.join(
    f'{DV[j][:22]}:{100 * (A.vote([k for k in DEP if k != j]).mean() - v0a.mean()):+.2f}/{A.im(A.vote([k for k in DEP if k != j])) - A.im(v0a):+.2f}'
    f'|{100 * (B.vote([k for k in DEP if k != j]).mean() - v0b.mean()):+.2f}/{B.im(B.vote([k for k in DEP if k != j])) - B.im(v0b):+.2f}' for j in DEP), flush=True)
pickle.dump({c: [DV[k] for k in s] for c, s in CH.items()}, open(f'src/experiments/e337_dynamic_pool/xsplit_{ds}.pkl', 'wb'))
