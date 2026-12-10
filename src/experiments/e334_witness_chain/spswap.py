#!/usr/bin/env python3
"""e334 步骤 11(零 GPU,SParC train 镜像):逐槽 留一 / 换入独立运行(plain),同 swaps.py 口径(复刻栈 + U/IX/NOJ2/NOR4PREF,train 自造测试库)。"""
import os, sys, json
os.environ.update(UGROUND='1', IXPREF='1', NOJ2='1', NOR4PREF='1')
sys.path.insert(0, 'src/experiments/e326_cosql_train_mirror')
from slot_swap import S, BASE, labeled
from repr_rule import metr

runs0, tag0 = (os.environ['RUNS'].split(','), os.environ.get('TAG')) if os.environ.get('RUNS') else BASE['sparc']; A = labeled('sparc', runs0, tag0)
sel = lambda T: [S.select(t, prune=False, use_route=False) for t in T]
W = sel(A); q0, i0, D0 = metr(A, [w['ok'] for w in W])
NEW = {r: [t['cands'][0] for t in labeled('sparc', [r] * 8, 'e334_' + r)] for r in sys.argv[1:]}


def swap(sub):
    T = json.loads(json.dumps(A))
    for i, t in enumerate(T):
        for k, r in sub.items(): t['cands'][k] = dict(slot=k, raw='', sql='', r4=False, ok=False) if r is None else dict(NEW[r][i], slot=k)
    T = S.set_ctx(T); b = sel(T); q, im, D = metr(T, [x['ok'] for x in b])
    w = sum(y['ok'] and not x['ok'] for x, y in zip(W, b)); l = sum(x['ok'] and not y['ok'] for x, y in zip(W, b))
    dw = sum(all(D[d]) and not all(D0[d]) for d in D0); dl = sum(all(D0[d]) and not all(D[d]) for d in D0)
    return q - q0, im - i0, w, l, dw, dl


f = lambda r: f'{r[0]:+.2f}/{r[1]:+.2f}({r[2]}/{r[3]},{r[4]}/{r[5]})'
print(f'SParC train 现役复刻栈 {q0:.2f}/{i0:.2f};' + ' '.join(f'{r} 单链 {100*sum(c["ok"] for c in v)/len(A):.1f}' for r, v in NEW.items()))
for k in range(8):
    print(f'槽{k} {runs0[k][7:]:26s} 单链 {100*sum(t["cands"][k]["ok"] for t in A)/len(A):5.1f} | 留一 {f(swap({k: None}))}' + ''.join(f' | {r} {f(swap({k: r}))}' for r in NEW), flush=True)
