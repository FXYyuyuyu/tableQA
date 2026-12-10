#!/usr/bin/env python3
"""e183-B:反向用法——与上一轮选中答案共享前提的链的票是相关证据,打折;只在不确定轮(票差 ≤ g)生效。
w_c = 1 − μ·[c 的上一轮答案 = 上一轮选中答案]。train 选 (μ, g),dev 只看。"""
import os, sys
import numpy as np
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e163_first_error', 'src/experiments/e183_dialog_select']
import anatomy as A
from blocs import load
from j5 import run_dialogs, base_score, im, NM


def make(SIG, mu, gmax):
    def f(k, g, ctx):
        c = sorted((len(v) for v in g.values()), reverse=True)
        if not ctx['keys'] or len(g) < 2 or c[0] - c[1] > gmax: return base_score(k, g, ctx)
        pk, ps = ctx['keys'][-1], ctx['sel'][-1]
        w = {n: 1 - mu * (SIG[(n, pk)] is not None and SIG[(n, pk)] == ps) for n in NM}
        return max(g, key=lambda s: (round(sum(w[n] for n in g[s]), 6), len(g[s]), -min(NM.index(n) for n in g[s])))
    return f


for split in ('train', 'dev'):
    keys, OK, SIG, FORM = load(split)
    _, META, SQL, _ = A.load(split)
    ok0, _, _ = run_dialogs(keys, OK, SIG, FORM, SQL, base_score)
    print(f'\n## {split}:简化数票 {100*np.mean(list(ok0.values())):.2f} / IM {im(keys, ok0):.2f}')
    for gmax in (0, 1, 2):
        for mu in (0.1, 0.25, 0.5, 0.75):
            ok, _, _ = run_dialogs(keys, OK, SIG, FORM, SQL, make(SIG, mu, gmax))
            w = sum(ok[k] and not ok0[k] for k in keys); l = sum(ok0[k] and not ok[k] for k in keys)
            print(f'  票差≤{gmax} μ={mu:<5} QM {100*np.mean(list(ok.values())):.2f}({w:>2}/{l:>2})  IM {im(keys, ok):.2f}')
