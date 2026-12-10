#!/usr/bin/env python3
"""e327 步骤 3:候选链评估(CoSQL train 镜像,TS 口径,复刻栈 + U/IX/NOJ2)。用户 10-30 要求的三个量:
(a) 池投票错轮上本链答对数(全部 / 追问 / 第 3 轮+ / 池无对),及其中"首错轮"(此前各轮池全对,决定 IM)
(b) 本链错时与胜者同错率(条件同错)
(c) 逐槽替换的整段指标(投票层近似:候选为独立运行)。现役 8 链同口径作对照。
用法:cand_eval.py <运行名> [...]"""
import os, sys
from collections import defaultdict, Counter
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'; os.chdir(REPO)
os.environ.update(UNCAST='1', UGROUND='1', IXPREF='1', NOJ2='1')
sys.path[:0] = [REPO, 'src', 'src/experiments/e273_select_train', 'src/experiments/e278_train_testsuite', 'src/experiments/e286_em_select', 'src/experiments/e326_cosql_train_mirror']
import sel as S
from slot_swap import BASE, labeled
from repr_rule import metr

sig = lambda c, db: (S.exq(c['sql'], db) or {}).get('sig') if c['sql'] else None


def pos(T):
    by = defaultdict(list)
    for i, t in enumerate(T): by[t['did']].append((t['tid'], i))
    P = {}
    for d, v in by.items():
        for p, (_, i) in enumerate(sorted(v)): P[i] = p
    return P, by


def stats(nm, A, W, cs, P, first_err):
    c = Counter()
    for i, (t, w, x) in enumerate(zip(A, W, cs)):
        sx = sig(x, t['db'])
        if not x['ok']: c['错'] += 1; c['错·同胜者'] += sx is not None and sx == sig(w, t['db'])
        if w['ok']: continue
        nor = not any(o['ok'] for o in t['cands'] if o is not x)
        c['池错'] += 1; c['对'] += x['ok']; c['对·追问'] += x['ok'] and P[i] > 0; c['对·3+'] += x['ok'] and P[i] >= 2
        c['对·池无对'] += x['ok'] and nor; c['对·首错轮'] += x['ok'] and i in first_err
    n = len(A)
    return (f"{nm:22s} 单链 {100*sum(x['ok'] for x in cs)/n:5.1f} | 池错 {c['池错']} 中对 {c['对']:3d}(追问 {c['对·追问']:3d},3+ {c['对·3+']:3d},"
            f"其余链全错 {c['对·池无对']:3d},首错轮 {c['对·首错轮']:3d})| 错时同胜者 {100*c['错·同胜者']/max(1,c['错']):.0f}%")


if __name__ == '__main__':
    runs0, tag0 = BASE['cosql']; A = labeled('cosql', runs0, tag0)
    W = [S.select(t, prune=False, use_route=False) for t in A]; P, by = pos(A)
    q0, i0, D0 = metr(A, [w['ok'] for w in W])
    first_err = set()
    for d, v in by.items():
        for _, i in sorted(v):
            if not W[i]['ok']: first_err.add(i); break
    print(f'现役池 {q0:.2f}/{i0:.2f};首错轮 {len(first_err)}')
    for k, r in enumerate(runs0): print(stats(f'现役 槽{k} {r[11:]}', A, W, [t['cands'][k] for t in A], P, first_err), flush=True)
    for rn in sys.argv[1:]:
        X = labeled('cosql', [rn] * 8, 'e327_' + rn)
        assert [(t['did'], t['tid']) for t in X] == [(t['did'], t['tid']) for t in A]
        print(stats(rn, A, W, [t['cands'][0] for t in X], P, first_err), flush=True)
        line = f'  {rn} 换槽 Δ QM/IM(轮赢/输,段赢/输):'
        for k in range(len(runs0)):
            B = labeled('cosql', [rn if j == k else r for j, r in enumerate(runs0)], f'{tag0}_sw_{k}{rn}')
            b = [S.select(t, prune=False, use_route=False) for t in B]; q, im, DB = metr(B, [x['ok'] for x in b])
            w = sum(y['ok'] and not x['ok'] for x, y in zip(W, b)); l = sum(x['ok'] and not y['ok'] for x, y in zip(W, b))
            dw = sum(all(DB[d]) and not all(D0[d]) for d in D0); dl = sum(all(D0[d]) and not all(DB[d]) for d in D0)
            line += f' 槽{k} {q-q0:+.2f}/{im-i0:+.2f}({w}/{l},{dw}/{dl})'
        print(line, flush=True)
