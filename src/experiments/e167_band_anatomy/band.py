#!/usr/bin/env python3
"""e167:可翻盘带解剖——该改哪条链、改什么,才能带内净翻对(train 镜像设计;dev 只作同构对照)。零 GPU。

可翻盘带 B = 现役 8 链在该轮有 ≥2 簇且前两簇票差 ≤1(同 e164)。对每条链 n 模拟两种单链改变:
  可救(gain):基准数票错、池内有正解、把 n 的答案换成正解后重新数票变对;
  易碎(risk):基准数票对、把 n 的答案换成一个新的错答案后重新数票变错。
一个针对 n 的变体理想地"在可救轮改对、在易碎轮不改"。同时拆可救轮上 n 与正解的差异分量
(投影 / 条件 / 聚合分组 / 排序条数 / 用表 / 集合嵌套,多标签),以及首轮 / 追问。
"""
import os, sys
from collections import Counter, defaultdict
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e163_first_error', 'src/experiments/e164_flip_band']
import anatomy as A
from blocs import load
from first_error import parts
from flip_band import vote

SENT = ('__WRONG__',)


def diff(a, b):
    pa, pb = parts(a), parts(b)
    if pa is None or pb is None: return {'无法解析'}
    d = set()
    if pa['proj'] != pb['proj']: d.add('投影')
    if pa['conds'] != pb['conds']: d.add('条件')
    if (pa['aggs'], pa['grp']) != (pb['aggs'], pb['grp']): d.add('聚合分组')
    if pa['order'] != pb['order']: d.add('排序条数')
    if pa['tabs'] != pb['tabs']: d.add('用表')
    if pa['setop'] != pb['setop']: d.add('集合嵌套')
    return d or {'同结构(取值/写法)'}


def analyse(split):
    keys, OK, SIG, FORM = load(split)
    _, META, SQL, _ = A.load(split)
    B = []
    for k in keys:
        c = Counter(SIG[(n, k)] for n in A.NM if SIG[(n, k)] is not None).most_common(2)
        if len(c) >= 2 and c[0][1] - c[1][1] <= 1: B.append(k)
    base = {k: vote(A.NM, k, OK, SIG, FORM) for k in B}
    print(f'\n######## {split}:可翻盘带 {len(B)} 轮,基准带内对 {sum(base.values())} / 错 {len(B)-sum(base.values())};'
          f'带内错且池有正解 {sum(not base[k] and any(OK[(n,k)] for n in A.NM) for k in B)}')
    G = defaultdict(list); R = defaultdict(list)
    for k in B:
        right = [n for n in A.NM if OK[(n, k)]]
        for n in A.NM:
            if not base[k] and right and not OK[(n, k)]:
                s2, o2 = dict(SIG), dict(OK); s2[(n, k)] = SIG[(right[0], k)]; o2[(n, k)] = True
                if vote(A.NM, k, o2, s2, FORM): G[n].append((k, right[0]))
            if base[k] and OK[(n, k)]:
                s2, o2 = dict(SIG), dict(OK); s2[(n, k)] = SENT; o2[(n, k)] = False
                if not vote(A.NM, k, o2, s2, FORM): R[n].append(k)
    print(f'  {"链":<14}{"可救":>5}{"易碎":>5}{"可救·首轮":>8}{"  可救轮上 与正解的差异分量"}')
    comp_all = Counter()
    for n in A.NM:
        comp = Counter()
        for k, r in G[n]:
            for c in diff(SQL[(n, k)], SQL[(r, k)]): comp[c] += 1
        comp_all.update(comp)
        print(f'  {n:<14}{len(G[n]):>5}{len(R[n]):>5}{sum(k[1]==0 for k,_ in G[n]):>8}   ' + ' '.join(f'{c}{v}' for c, v in comp.most_common()))
    # 可救轮的"唯一关键链"数:多少带内错轮只要任意一条链改对就翻
    need = Counter(sum(any(kk == k for kk, _ in G[n]) for n in A.NM) for k in B if not base[k])
    print('  带内错轮按"单改一条即翻的链数"分布:' + ' / '.join(f'{a} 条 {b} 轮' for a, b in sorted(need.items())))
    return {n: (len(G[n]), len(R[n])) for n in A.NM}, G, R, SQL, META


if __name__ == '__main__':
    t = analyse('train')[0]
    d = analyse('dev')[0]
    print('\n## 两划分对照(可救 − 易碎 = 该链"完美变体"的带内净上限;真实变体会伤到易碎轮)')
    for n in A.NM: print(f'  {n:<14} train {t[n][0]:>3}/{t[n][1]:<3}  dev {d[n][0]:>3}/{d[n][1]:<3}')
