#!/usr/bin/env python3
"""e163-B/C:共错结构与两种不依赖 train 名次的聚合(零 GPU)。

B 共错结构:8 条现役链两两"给出同一个错误答案"的比率(同错率,需 gold,只作描述);
  以及"多数票错"轮中,错误多数派的成员构成(哪些链常一起错)。
C 聚合(都只用测试划分自身的无标注信息,不用 train 名次):
  C1 阵营折算:在本划分的"有分歧轮"上算两两同答案率(无标注);按阈值 θ 做单链接聚类得阵营;
     每个阵营总票权 = 1(阵营内均分)。θ 在 train 上选,dev 一次。
  C2 无监督可靠度(one-coin Dawid–Skene):每条链一个正确率 p_i,EM 在本划分上估计(不用 gold);
     票权 = log(p_i (K_t−1)/(1−p_i)),K_t = 该轮簇数。
  两种都只在"有分歧轮"上生效;报 QM 与 IM(简化数票口径),以及可翻盘带上的翻对 / 翻错。
"""
import json, math, os, sys
import numpy as np
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = ['src/experiments/e149_oracle_anatomy']
import anatomy as A
from transform_probe import canon, run


def load(split):
    keys, META, SQL, TSL = A.load(split)
    jobs = sorted({(SQL[(n, k)], META[k]['db']) for n in A.NM for k in keys} | {(META[k]['gold'], META[k]['db']) for k in keys})
    with ProcessPoolExecutor(max_workers=20) as ex: RAW = dict(ex.map(run, jobs, chunksize=64))
    CAN = {a: canon(r) for a, r in RAW.items()}
    if TSL is not None: OK = TSL
    else:
        def ok(s, k):
            g = (META[k]['gold'], META[k]['db']); c = CAN.get((s, META[k]['db']))
            if c is None or c != CAN[g]: return False
            return canon(RAW[(s, META[k]['db'])], True) == canon(RAW[g], True) if 'order by' in META[k]['gold'].lower() else True
        OK = {(n, k): ok(SQL[(n, k)], k) for n in A.NM for k in keys}
    SIG = {(n, k): CAN.get((SQL[(n, k)], META[k]['db'])) for n in A.NM for k in keys}
    FORM = {(n, k): float(A.E.SIGN @ A.E.form(SQL[(n, k)])) for n in A.NM for k in keys}
    return keys, OK, SIG, FORM


def choose(keys, OK, SIG, FORM, w=None):
    """w: None=等权;dict 链→权 或 callable(k)→dict。返回 {k: 是否答对}。"""
    out = {}
    for k in keys:
        g = defaultdict(list)
        for n in A.NM:
            if SIG[(n, k)] is not None: g[SIG[(n, k)]].append(n)
        if not g: out[k] = OK[(A.NM[0], k)]; continue
        ww = w(k) if callable(w) else w
        sc = lambda s: (sum(ww[n] for n in g[s]) if ww else len(g[s]), len(g[s]), -min(A.NM.index(n) for n in g[s]))
        best = max(g, key=sc)
        r = max(g[best], key=lambda n: (FORM[(n, k)], -A.NM.index(n)))
        out[k] = OK[(r, k)]
    return out


def contested(keys, SIG):
    return [k for k in keys if len({SIG[(n, k)] for n in A.NM if SIG[(n, k)] is not None}) >= 2]


def blocs(keys, SIG, theta):
    C = contested(keys, SIG)
    agree = {}
    for i, a in enumerate(A.NM):
        for b in A.NM[i + 1:]:
            both = [k for k in C if SIG[(a, k)] is not None and SIG[(b, k)] is not None]
            agree[(a, b)] = sum(SIG[(a, k)] == SIG[(b, k)] for k in both) / max(len(both), 1)
    parent = {n: n for n in A.NM}
    def f(x):
        while parent[x] != x: x = parent[x]
        return x
    for (a, b), v in agree.items():
        if v >= theta: parent[f(a)] = f(b)
    grp = defaultdict(list)
    for n in A.NM: grp[f(n)].append(n)
    w = {n: 1.0 / len(grp[f(n)]) for n in A.NM}
    return w, list(grp.values()), agree


def dawid_skene(keys, SIG, iters=50):
    p = {n: 0.7 for n in A.NM}
    C = contested(keys, SIG)
    for _ in range(iters):
        num = defaultdict(float); den = defaultdict(float)
        for k in C:
            g = defaultdict(list)
            for n in A.NM:
                if SIG[(n, k)] is not None: g[SIG[(n, k)]].append(n)
            K = len(g)
            lp = {}
            for s in g:
                v = 0.0
                for n in A.NM:
                    if SIG[(n, k)] is None: continue
                    v += math.log(p[n]) if SIG[(n, k)] == s else math.log((1 - p[n]) / max(K - 1, 1))
                lp[s] = v
            m = max(lp.values()); z = sum(math.exp(v - m) for v in lp.values())
            post = {s: math.exp(v - m) / z for s, v in lp.items()}
            for n in A.NM:
                if SIG[(n, k)] is None: continue
                num[n] += post[SIG[(n, k)]]; den[n] += 1
        p = {n: min(max(num[n] / max(den[n], 1), 0.05), 0.95) for n in A.NM}
    return p


def im(keys, ok):
    D = defaultdict(list)
    for k in keys: D[k[0]].append(k)
    return 100 * sum(all(ok[k] for k in ks) for ks in D.values()) / len(D)


def main():
    for split in ('train', 'dev'):
        keys, OK, SIG, FORM = load(split)
        base = choose(keys, OK, SIG, FORM)
        C = set(contested(keys, SIG))
        print(f'\n######## {split}:{len(keys)} 轮,有分歧轮 {len(C)};等权数票 QM {100*np.mean(list(base.values())):.2f} / IM {im(keys, base):.2f}')
        # B:同错率(描述)
        same_wrong = {}
        for i, a in enumerate(A.NM):
            for b in A.NM[i + 1:]:
                ks = [k for k in keys if not OK[(a, k)] and not OK[(b, k)]]
                same_wrong[(a, b)] = sum(SIG[(a, k)] is not None and SIG[(a, k)] == SIG[(b, k)] for k in ks) / max(len(ks), 1)
        top = sorted(same_wrong.items(), key=lambda x: -x[1])[:6]
        print('  两两同错(都错时给同一错答案)最高:' + ' / '.join(f'{a}-{b} {100*v:.0f}%' for (a, b), v in top))
        print('  最低:' + ' / '.join(f'{a}-{b} {100*v:.0f}%' for (a, b), v in sorted(same_wrong.items(), key=lambda x: x[1])[:4]))
        M = [k for k in keys if not base[k] and any(OK[(n, k)] for n in A.NM)]
        comp = Counter()
        for k in M:
            g = Counter(SIG[(n, k)] for n in A.NM if SIG[(n, k)] is not None)
            ws = g.most_common(1)[0][0]
            for n in A.NM:
                if SIG[(n, k)] == ws: comp[n] += 1
        print(f'  多数票错的 {len(M)} 轮里,各链出现在错误多数派中的次数:' + ' / '.join(f'{n} {v}' for n, v in comp.most_common()))
        # C1 阵营折算
        for theta in (0.60, 0.65, 0.70, 0.75, 0.80):
            w, grp, _ = blocs(keys, SIG, theta)
            v = choose(keys, OK, SIG, FORM, w)
            win = sum(v[k] and not base[k] for k in keys); loss = sum(base[k] and not v[k] for k in keys)
            print(f'  C1 阵营折算 θ={theta:.2f}:QM {100*np.mean(list(v.values())):.2f}({win}/{loss}) IM {im(keys, v):.2f}  阵营 ' +
                  ' | '.join('+'.join(g) for g in grp if len(g) > 1))
        # C2 无监督可靠度
        p = dawid_skene(keys, SIG)
        def wfun(k):
            K = len({SIG[(n, k)] for n in A.NM if SIG[(n, k)] is not None})
            return {n: math.log(p[n] * max(K - 1, 1) / (1 - p[n])) for n in A.NM}
        v = choose(keys, OK, SIG, FORM, wfun)
        win = sum(v[k] and not base[k] for k in keys); loss = sum(base[k] and not v[k] for k in keys)
        print(f'  C2 Dawid–Skene(本划分无标注估计)p = ' + ' '.join(f'{n}:{p[n]:.2f}' for n in A.NM))
        print(f'     QM {100*np.mean(list(v.values())):.2f}({win}/{loss}) IM {im(keys, v):.2f}')
        acc = {n: np.mean([OK[(n, k)] for k in C]) for n in A.NM}
        print('     (对照:各链在有分歧轮上的真实正确率 ' + ' '.join(f'{n}:{acc[n]:.2f}' for n in A.NM) + ')')


if __name__ == '__main__':
    main()


def gated(split):
    """用户第 6 条:只在可翻盘带(等权数票的票差 ≤ gap)换用 C1 / C2,其余保持等权数票。"""
    keys, OK, SIG, FORM = load(split)
    base = choose(keys, OK, SIG, FORM)
    margin = {}
    for k in keys:
        g = Counter(SIG[(n, k)] for n in A.NM if SIG[(n, k)] is not None).most_common(2)
        margin[k] = (g[0][1] - (g[1][1] if len(g) > 1 else 0)) if g else 99
    p = dawid_skene(keys, SIG)
    def wfun(k):
        K = len({SIG[(n, k)] for n in A.NM if SIG[(n, k)] is not None})
        return {n: math.log(p[n] * max(K - 1, 1) / (1 - p[n])) for n in A.NM}
    w1, _, _ = blocs(keys, SIG, 0.65)
    alt = {'C1 阵营折算 θ=0.65': choose(keys, OK, SIG, FORM, w1), 'C2 Dawid–Skene': choose(keys, OK, SIG, FORM, wfun)}
    print(f'\n## {split} 门控(只在票差 ≤ gap 的轮换用)')
    for name, v in alt.items():
        for gap in (0, 1, 2):
            new = {k: (v[k] if margin[k] <= gap else base[k]) for k in keys}
            win = sum(new[k] and not base[k] for k in keys); loss = sum(base[k] and not new[k] for k in keys)
            print(f'  {name:<20} gap≤{gap}:开火轮 {sum(margin[k] <= gap and len({SIG[(n,k)] for n in A.NM}) > 1 for k in keys):>4}  '
                  f'QM {100*np.mean(list(new.values())):.2f}({win}/{loss})  IM {im(keys, new):.2f}')


if __name__ == '__main__' and os.environ.get('GATED'):
    for sp in ('train', 'dev'): gated(sp)
