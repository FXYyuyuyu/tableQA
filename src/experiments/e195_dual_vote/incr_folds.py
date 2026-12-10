#!/usr/bin/env python3
"""e195-(4) 增量共识的库 5 折稳定性 + dev 一次性检验(同一实现)。签名:exec(执行结果差分)/ ast(e191 粗粒度)。
用法:python incr_folds.py train | python incr_folds.py dev <exec|ast> <λ>"""
import os, random, sys
import numpy as np
from collections import Counter, defaultdict
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e195_dual_vote', 'src/experiments/e191_change_select']
import analyze as AN
import change_vote as CV


def run(d, kind, lam):
    P = d['pool']; keys = d['keys']; rows = {(n, k): (set(d['SIG'][(n, k)]) if d['SIG'][(n, k)] is not None else None) for n in P for k in keys}
    CV.COARSE = True
    def sig(n, k):
        if k[1] == 0: return None
        if kind == 'ast': return CV.change_sig(d['SQ'][(n, (k[0], k[1] - 1))], d['SQ'][(n, k)])
        c, p = rows[(n, k)], rows[(n, (k[0], k[1] - 1))]
        return None if c is None or p is None else (frozenset(c - p), frozenset(p - c))
    CS = {(n, k): sig(n, k) for n in P for k in keys}
    D = defaultdict(list)
    for k in keys: D[k[0]].append(k)
    ch = {}; sel = {}
    for dd, ks in D.items():
        prev = None
        for k in sorted(ks, key=lambda x: x[1]):
            a = AN.groups(P, {n: d['SIG'][(n, k)] for n in P})
            if not a: sel[k] = d['lab'](P[0], k); prev = None; continue
            A_ = max(a, key=lambda s: (len(a[s]), -min(P.index(n) for n in a[s]))); s = A_
            if k[1] > 0 and prev is not None:
                H = [n for n in P if d['SIG'][(n, (k[0], k[1] - 1))] == prev]
                cnt = Counter(CS[(n, k)] for n in P if CS[(n, k)] is not None)
                sc = {g: len(m) + lam * max([cnt.get(CS[(n, k)], 0) for n in m if n in H and CS[(n, k)] is not None] or [0]) for g, m in a.items()}
                s = max(a, key=lambda g: (sc[g], len(a[g]), -min(P.index(n) for n in a[g])))
            sel[k] = AN.ok_of(d, k, s, a, {})
            if s != A_:
                bo = AN.ok_of(d, k, A_, a, {}); ch[k] = (sel[k] and not bo) - (bo and not sel[k])
            prev = s
    return sel, ch, D


def main():
    split = sys.argv[1]; d = AN.setup(split) if split == 'train' else None
    if split == 'dev':
        d = AN.setup('dev')
    keys = d['keys']; base = {}
    dbs = sorted({d['META'][k]['db'] for k in keys}); rng = random.Random(0); rng.shuffle(dbs); fold = {db: i % 5 for i, db in enumerate(dbs)}
    combos = [(kind, lam) for kind in ('exec', 'ast') for lam in (1.0, 2.0)] if split == 'train' else [(sys.argv[2], float(sys.argv[3]))]
    sel0, _, D = run(d, 'exec', 0.0)
    q0 = 100 * np.mean(list(sel0.values())); i0 = 100 * np.mean([all(sel0[k] for k in ks) for ks in D.values()])
    for kind, lam in combos:
        sel, ch, D = run(d, kind, lam)
        fn = [0] * 5
        for k, v in ch.items(): fn[fold[d['META'][k]['db']]] += v
        w = sum(v > 0 for v in ch.values()); l = sum(v < 0 for v in ch.values())
        q = 100 * np.mean(list(sel.values())); im = 100 * np.mean([all(sel[k] for k in ks) for ks in D.values()])
        print(f'{split} {kind} λ={lam}: 改选 {len(ch)},改对 {w} / 改错 {l}(精度 {100*w/max(w+l,1):.0f}%);各折净 {fn};QM {q-q0:+.2f} IM {im-i0:+.2f}')


if __name__ == '__main__':
    main()
