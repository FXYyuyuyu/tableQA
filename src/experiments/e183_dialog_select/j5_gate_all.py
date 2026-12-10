#!/usr/bin/env python3
"""e183 J5(用户第 2 点):把 A7 的门控推广到现役 8 条链。门控关 = 本链上一轮答案与其余链一致的条数 < θ。
每条链:关门率、关门时本链上一轮确实错的比例(门控精度)、关门轮本链当前正确率。
池级上下界(简化数票):把关门轮上"上一轮错且本轮错"的链全部改成正解(乐观)/ 把"上一轮对且本轮对"的链全部改错(悲观),看数票翻对 / 翻错多少轮。
另:A 系列实测的独立模式收益(A5i − A5,在 S_pool 0–2 的追问轮)作为"关门后能改对多少"的参考。"""
import os, sys
import numpy as np
from collections import Counter, defaultdict
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e163_first_error']
import anatomy as A
from blocs import load

NM = A.NM
RIGHT = ('__RIGHT__',); WRONG = ('__WRONG__',)


def vote(k, SIG, FORM, OK, override):
    g = defaultdict(list)
    for n in NM:
        s = override.get((n, k), SIG[(n, k)])
        if s is not None: g[s].append(n)
    if not g: return OK[(NM[0], k)]
    best = max(g, key=lambda s: (len(g[s]), -min(NM.index(n) for n in g[s])))
    if best == RIGHT: return True
    if best == WRONG: return False
    r = max(g[best], key=lambda n: (FORM[(n, k)], -NM.index(n)))
    return override.get(('ok', r, k), OK[(r, k)])


for split in ('train', 'dev'):
    keys, OK, SIG, FORM = load(split)
    uk = [k for k in keys if k[1] > 0]
    print(f'\n######## {split}:追问 {len(uk)} 轮')
    for th in (1, 2, 3):
        print(f'  θ={th}')
        closed = {}
        for n in NM:
            c = Counter()
            for k in uk:
                p = (k[0], k[1] - 1)
                agree = sum(SIG[(m, p)] is not None and SIG[(m, p)] == SIG[(n, p)] for m in NM if m != n)
                cl = agree < th; closed[(n, k)] = cl
                if cl:
                    c['关'] += 1; c['上轮错'] += not OK[(n, p)]; c['本轮对'] += OK[(n, k)]
            if th == 2:
                print(f'    {n:<10} 关门 {c["关"]:>4}({100*c["关"]/len(uk):4.1f}%):上一轮确实错 {100*c["上轮错"]/max(c["关"],1):5.1f}%;关门轮本轮对 {100*c["本轮对"]/max(c["关"],1):5.1f}%')
        base = {k: vote(k, SIG, FORM, OK, {}) for k in keys}
        opt, pes = {}, {}
        for k in uk:
            p = (k[0], k[1] - 1)
            for n in NM:
                if not closed[(n, k)]: continue
                if not OK[(n, p)] and not OK[(n, k)]: opt[(n, k)] = RIGHT
                if OK[(n, p)] and OK[(n, k)]: pes[(n, k)] = WRONG
        vo = {k: vote(k, SIG, FORM, OK, opt) for k in uk}; vp = {k: vote(k, SIG, FORM, OK, pes) for k in uk}
        tot = sum(closed.values())
        print(f'    全部链关门次数 {tot};乐观(关门且上下轮都错的链全改对):数票翻对 {sum(vo[k] and not base[k] for k in uk)} / 翻错 {sum(base[k] and not vo[k] for k in uk)};'
              f'悲观(关门且上下轮都对的链全改错):翻对 {sum(vp[k] and not base[k] for k in uk)} / 翻错 {sum(base[k] and not vp[k] for k in uk)}')
