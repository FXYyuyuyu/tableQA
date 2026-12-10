#!/usr/bin/env python3
"""e202-5 程式族加权投票(e199 发现"重复槽 = 最强程式的隐式加权"的显式版本)。T1 池,train 官方口径。
族:结构化(e055 / e170 / e005)、A7、规划、编辑、链改、词表;权重 ∈ {0.5, 0.75, 1, 1.5, 2},坐标上升(从全 1 出发,3 轮)。
库 5 折嵌套 CV:4 折选权重,留出折计 赢 / 输;门 = 精度 ≥71%、净 ≥ +3、无负折。"""
import os, random, sys
from collections import defaultdict
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e202_post_checks']
import j5 as J

FAM = {'e055首轮池': 'S', 'O·e170槽': 'S', 'e005': 'S', 'A7': 'A', '两步规划': 'P', '编辑式': 'E', '链式改写v2': 'R', '编辑词表': 'W'}
GRID = (0.5, 0.75, 1.0, 1.5, 2.0)


def main():
    d = J.build('train'); keys = d['keys']; P = d['P']
    dbs = sorted({d['META'][k]['db'] for k in keys}); rng = random.Random(0); rng.shuffle(dbs); fold = {db: i % 5 for i, db in enumerate(dbs)}
    G = {}
    for k in keys:
        g = defaultdict(list)
        for n in P:
            if d['SIG'][(n, k)] is not None: g[d['SIG'][(n, k)]].append(n)
        G[k] = g
    def pick(k, W):
        g = G[k]
        if not g: return P[0]
        b = max(g, key=lambda s: (sum(W[FAM[n]] for n in g[s]), len(g[s]), -min(P.index(n) for n in g[s])))
        return max(g[b], key=lambda n: (d['FORM'][(n, k)], -P.index(n)))
    ONE = {f: 1.0 for f in set(FAM.values())}
    base = {k: d['lab'](pick(k, ONE), k) for k in keys}
    def score(ks, W):
        w = l = 0
        for k in ks:
            v = d['lab'](pick(k, W), k); w += v and not base[k]; l += base[k] and not v
        return w, l
    def fit(ks):
        W = dict(ONE)
        for _ in range(3):
            for f in sorted(W):
                best = max(GRID, key=lambda x: (lambda wl: (wl[0] - wl[1], -abs(x - 1)))(score(ks, dict(W, **{f: x}))))
                W[f] = best
        return W
    Wt = Wl = 0; fn = []
    for f in range(5):
        tr = [k for k in keys if fold[d['META'][k]['db']] != f]; te = [k for k in keys if fold[d['META'][k]['db']] == f]
        W = fit(tr); w, l = score(te, W); Wt += w; Wl += l; fn.append(w - l)
        print(f'  折 {f}:权重 {W};留出 改对 {w} / 改错 {l}')
    print(f'嵌套 CV 合计:改对 {Wt} / 改错 {Wl},精度 {100*Wt/max(Wt+Wl,1):.0f}%,各折 {fn}')
    Wall = fit(keys); w, l = score(keys, Wall)
    print(f'全 train 拟合权重 {Wall}:改对 {w} / 改错 {l}(样本内)')


if __name__ == '__main__':
    main()
