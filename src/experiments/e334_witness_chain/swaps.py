#!/usr/bin/env python3
"""e334 步骤 7(零 GPU,CoSQL train 镜像):换槽依据 + 双槽入池。
(1) 每槽：单链、错时同胜者率、留一损失(该槽置空后 Δ QM/IM),与 witness / plain 换入该槽的 Δ 对照;
(2) witness + plain 同时换入两个槽:预先指定 = 同错率最高两槽(用户:换"多数的错误槽"),另报全部 28 对作参照。
换槽在内存中替换候选(与 cand_eval 重建缓存等价，首行核对 witness_nl 槽 7)。"""
import os, sys, json, itertools
from collections import defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from attrib import S, BASE, labeled, sig
from repr_rule import metr

runs0, tag0 = BASE['cosql']; A = labeled('cosql', runs0, tag0)
sel = lambda T: [S.select(t, prune=False, use_route=False) for t in T]
W = sel(A); q0, i0, D0 = metr(A, [w['ok'] for w in W])
NEW = {r: [t['cands'][0] for t in labeled('cosql', [r] * 8, 'e327_' + r)] for r in sys.argv[1:] or ['e334t_witness_nl', 'e327t_plain']}


def swap(sub):
    """sub = {槽: 运行名 或 None(置空)}"""
    T = json.loads(json.dumps(A))
    for i, t in enumerate(T):
        for k, r in sub.items():
            c = dict(slot=k, raw='', sql='', r4=False, ok=False) if r is None else dict(NEW[r][i], slot=k)
            t['cands'][k] = c
    T = S.set_ctx(T) if S.UGROUND else T
    b = sel(T); q, im, D = metr(T, [x['ok'] for x in b])
    w = sum(y['ok'] and not x['ok'] for x, y in zip(W, b)); l = sum(x['ok'] and not y['ok'] for x, y in zip(W, b))
    dw = sum(all(D[d]) and not all(D0[d]) for d in D0); dl = sum(all(D0[d]) and not all(D[d]) for d in D0)
    return q - q0, im - i0, w, l, dw, dl


f = lambda r: f'{r[0]:+.2f}/{r[1]:+.2f}({r[2]}/{r[3]},{r[4]}/{r[5]})'
print(f'现役 {q0:.2f}/{i0:.2f};核对 witness_nl 槽7 = {f(swap({7: "e334t_witness_nl"}))}(cand_eval:+0.19/+0.50(16/12,7/4))', flush=True)
sw = {}
for k in range(8):
    cs = [t['cands'][k] for t in A]; n = len(A)
    wr = [i for i in range(n) if not cs[i]['ok']]; same = sum(sig(cs[i], A[i]['db']) is not None and sig(cs[i], A[i]['db']) == sig(W[i], A[i]['db']) for i in wr)
    sw[k] = same / len(wr)
    line = f'槽{k} {runs0[k][11:]:16s} 单链 {100*sum(c["ok"] for c in cs)/n:5.1f} 同错 {100*sw[k]:3.0f}% | 留一 {f(swap({k: None}))}'
    for r in NEW: line += f' | {r[5:]} {f(swap({k: r}))}'
    print(line, flush=True)
if len(NEW) >= 2:
    r1, r2 = list(NEW)[:2]
    top = sorted(range(8), key=lambda k: -sw[k])[:2]
    print(f'\n预先指定(同错率最高两槽 {top}):{r1}→槽{top[0]} {r2}→槽{top[1]} {f(swap({top[0]: r1, top[1]: r2}))};对调 {f(swap({top[0]: r2, top[1]: r1}))}', flush=True)
    R = []
    for a, b in itertools.permutations(range(8), 2):
        R.append(((a, b), swap({a: r1, b: r2})))
    R.sort(key=lambda x: (-x[1][1], -x[1][0]))
    print(f'全部 56 种({r1}→a, {r2}→b),按 ΔIM 排序:')
    for (a, b), r in R: print(f'  a={a} b={b} {f(r)}')
    pos = sum(r[1] > 0 and r[0] >= 0 for _, r in R); print(f'ΔQM≥0 且 ΔIM>0:{pos}/56;ΔIM 均值 {sum(r[1] for _, r in R)/56:+.2f}')
