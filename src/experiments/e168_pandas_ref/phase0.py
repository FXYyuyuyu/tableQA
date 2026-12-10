#!/usr/bin/env python3
"""e168 阶段0(J5,零 GPU):用户门控"票差小 或 票差大但独立性低"的开火面、数票准确率、可赚上限与盈亏线;
以及池内有正解时"胜出簇 vs 正解簇"的差异是投影级还是行级(参照解只可能在行级差异上提供独立信息)。
独立性:在 train 有分歧轮上算两链同答案率,≥θ 的链并成一个阵营;胜出簇的"独立票数" = 其成员覆盖的阵营数。"""
import os, sys
import numpy as np
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e163_first_error']
import anatomy as A
from blocs import load, blocs
from transform_probe import run


def groups(k, SIG):
    g = defaultdict(list)
    for n in A.NM:
        if SIG[(n, k)] is not None: g[SIG[(n, k)]].append(n)
    return g


def vote_pick(k, SIG, FORM):
    g = groups(k, SIG)
    if not g: return None, g
    best = max(g, key=lambda s: (len(g[s]), -min(A.NM.index(n) for n in g[s])))
    return best, g


def colsets(rows):
    if not rows: return Counter()
    return Counter(tuple(sorted(map(repr, c))) for c in zip(*rows))


def relation(ra, rb):
    """ra / rb:两簇代表的原始行。投影级 = 行数相同且一方的列(按取值多重集)包含于另一方;否则行级。"""
    if ra is None or rb is None: return '执行失败'
    if len(ra) != len(rb): return '行级(行数不同)'
    a, b = colsets(ra), colsets(rb)
    if not (a - b) or not (b - a): return '投影级'
    return '行级(同行数取值不同)'


def main():
    ktr, OKt, SIGt, FORMt = load('train')
    theta_rows = []
    for th in (0.55, 0.60, 0.65, 0.70):
        _, grp, _ = blocs(ktr, SIGt, th)
        theta_rows.append((th, [g for g in grp if len(g) > 1]))
    print('train 阵营(两两同答案率 ≥ θ 合并):')
    for th, gs in theta_rows: print(f'  θ={th}: ' + (' | '.join('+'.join(g) for g in gs) or '全部独立'))
    TH = 0.60
    _, grp, _ = blocs(ktr, SIGt, TH)
    bloc = {n: i for i, g in enumerate(grp) for n in g}
    print(f'采用 θ={TH}:{len(grp)} 个阵营')
    for split in ('train', 'dev'):
        keys, OK, SIG, FORM = (ktr, OKt, SIGt, FORMt) if split == 'train' else load('dev')
        _, META, SQL, _ = A.load(split)
        rows = []
        for k in keys:
            best, g = vote_pick(k, SIG, FORM)
            if best is None: continue
            cnt = sorted((len(v) for v in g.values()), reverse=True)
            gap = cnt[0] - (cnt[1] if len(cnt) > 1 else 0)
            r = max(g[best], key=lambda n: (FORM[(n, k)], -A.NM.index(n)))
            vok = OK[(r, k)]
            ind = len({bloc[n] for n in g[best]})
            right = [s for s in g if any(OK[(n, k)] for n in g[s])]
            rows.append(dict(k=k, gap=gap, ind=ind, ncl=len(g), vok=vok, has=bool(right), best=best, right=right, g=g, win=cnt[0]))
        N = len(keys)
        def stratum(name, sel):
            S = [x for x in rows if sel(x)]
            if not S: return
            v = sum(x['vok'] for x in S); gain = sum(not x['vok'] and x['has'] for x in S)
            print(f'  {name:<34} {len(S):>4} 轮({100*len(S)/N:4.1f}%) 数票对 {v:>4}({100*v/len(S):5.1f}%)  '
                  f'可赚(数票错且池有正解){gain:>3} = {100*gain/N:.2f}pp  盈亏线(改判需胜过数票准确率){100*v/len(S):.0f}%')
        print(f'\n######## {split}:{N} 轮;数票 {100*np.mean([x["vok"] for x in rows]):.2f}')
        stratum('有分歧·票差≤1(可翻盘带)', lambda x: x['ncl'] >= 2 and x['gap'] <= 1)
        stratum('  其中 平票(票差0)', lambda x: x['ncl'] >= 2 and x['gap'] == 0)
        for lo in (1, 2, 3):
            stratum(f'票差≥2·胜出簇阵营数≤{lo}', lambda x, lo=lo: x['ncl'] >= 2 and x['gap'] >= 2 and x['ind'] <= lo)
        stratum('票差≥2·阵营数>3(用户:投票最优)', lambda x: x['ncl'] >= 2 and x['gap'] >= 2 and x['ind'] > 3)
        stratum('全票一致(1 簇)', lambda x: x['ncl'] == 1)
        # 可翻盘带内、数票错且池有正解:胜出簇 vs 正解簇 的差异层级
        B = [x for x in rows if x['ncl'] >= 2 and x['gap'] <= 1 and not x['vok'] and x['has']]
        jobs = []
        for x in B:
            k = x['k']; db = META[k]['db']
            jobs += [(SQL[(x['g'][x['best']][0], k)], db)] + [(SQL[(x['g'][s][0], k)], db) for s in x['right']]
        with ProcessPoolExecutor(max_workers=16) as ex: RAW = dict(ex.map(run, sorted(set(jobs)), chunksize=8))
        rel = Counter(); rank = Counter()
        for x in B:
            k = x['k']; db = META[k]['db']
            s = max(x['right'], key=lambda s: len(x['g'][s]))
            rel[relation(RAW[(SQL[(x['g'][x['best']][0], k)], db)], RAW[(SQL[(x['g'][s][0], k)], db)])] += 1
            order = sorted(x['g'], key=lambda c: -len(x['g'][c]))
            rank['正解簇=第2大' if order.index(s) == 1 else ('正解簇与胜出簇同票' if len(x['g'][s]) == x['win'] else '正解簇排第3及以后')] += 1
        print(f'  可翻盘带·数票错·池有正解 {len(B)} 轮:差异层级 ' + ' / '.join(f'{a} {b}' for a, b in rel.most_common()))
        print('     正解簇位置:' + ' / '.join(f'{a} {b}' for a, b in rank.most_common()))


if __name__ == '__main__':
    main()
