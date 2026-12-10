#!/usr/bin/env python3
"""e196 只撤上一轮 SQL vs e184 整段撤答案(同一耦合门控 θ=2),train 官方口径标签(e193)。
每种门控:单链 原 → 门控;关门轮 错→对 / 对→错;趋同事件(关门轮答案 = 其余 7 链多数)按"多数派对 / 错"拆分,
及"原答案是池中唯一正解被关掉";池简化数票 QM / IM、赢 / 输、pass@8。用法:python analyze.py [train]"""
import json, os, sys
import numpy as np
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e187_answer_type', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e164_flip_band',
                'src/experiments/e147_train_mirror', 'src/experiments/e184_sync_gate', 'src/experiments/e193_baserate']
from upper import load
from diag import ORIG
from transform_probe import run, canon
import labels as LB

split = sys.argv[1] if len(sys.argv) > 1 else 'train'
keys, OK, SIG, FORM, META, SQ, pool = load(split)
o = ORIG[split]; tag = 'e184' if split == 'train' else 'e184d'
orig_run = {n: o['e057首轮池' if n == 'O·e170槽' else n] for n in pool}
GATES = {'整段撤答案(e184)': 'g2', '只撤上一轮 SQL(e196)': 'sqg2'}
fn = 'src/experiments/e193_baserate/nd_labels_train.json'; ND = json.load(open(fn))
need = [f'{tag}_{g}_{orig_run[n]}' for g in GATES.values() for n in pool]
miss = [r for r in need if f'{r}|{keys[0][0]}|{keys[0][1]}' not in ND]
if miss: ND.update(LB.build(split, miss)); json.dump(ND, open(fn, 'w'))
lab = lambda n, k: ND[f'{n}|{k[0]}|{k[1]}']
D = defaultdict(list)
for k in keys: D[k[0]].append(k)
uk = [k for k in keys if k[1] > 0]


def vote(P, S, F, L, k):
    g = defaultdict(list)
    for n in P:
        if S[(n, k)] is not None: g[S[(n, k)]].append(n)
    if not g: return L(P[0], k)
    b = max(g, key=lambda s: (len(g[s]), -min(P.index(x) for x in g[s])))
    return L(max(g[b], key=lambda x: (F[(x, k)], -P.index(x))), k)


base = {k: vote(pool, SIG, FORM, lab, k) for k in keys}
q0 = 100 * np.mean(list(base.values())); i0 = 100 * np.mean([all(base[k] for k in ks) for ks in D.values()])
orc0 = 100 * np.mean([any(lab(n, k) for n in pool) for k in keys])
print(f'## {split}:e170 池 QM {q0:.2f} / IM {i0:.2f} / pass@8 {orc0:.2f}(官方口径)')
for gname, g in GATES.items():
    runs = {n: f'{tag}_{g}_{orig_run[n]}' for n in pool}
    GS = {}; IND = {}
    for n, r in runs.items():
        for l in open(f'src/runs/{r}/traces.jsonl', encoding='utf-8'):
            t = json.loads(l); k = (str(t['dialog_id']), int(t['turn_id']))
            if k in META: GS[(n, k)] = (t['pred_sql'] or '').strip(); IND[(n, k)] = bool(t.get('independent'))
    jobs = sorted({(GS[(n, k)], META[k]['db']) for n in pool for k in keys})
    with ProcessPoolExecutor(max_workers=24) as ex: CAN = {a: (canon(x) if x is not None else None) for a, x in ex.map(run, jobs, chunksize=64)}
    GSIG = {(n, k): CAN.get((GS[(n, k)], META[k]['db'])) for n in pool for k in keys}
    import anatomy as A
    GF = {(n, k): float(A.E.SIGN @ A.E.form(GS[(n, k)])) for n in pool for k in keys}
    glab = lambda n, k, runs=runs: lab(runs[n], k)
    print(f'\n######## {gname}')
    tot = Counter()
    for n in pool:
        c = Counter()
        for k in uk:
            if not IND.get((n, k)): continue
            c['关'] += 1; a, b = lab(n, k), glab(n, k); c['错→对'] += b and not a; c['对→错'] += a and not b
            oth = Counter(GSIG[(m, k)] for m in pool if m != n and GSIG[(m, k)] is not None)
            if oth and GSIG[(n, k)] is not None and GSIG[(n, k)] == oth.most_common(1)[0][0]:
                ms = oth.most_common(1)[0][0]
                maj_ok = glab([m for m in pool if m != n and GSIG[(m, k)] == ms][0], k)
                c['趋同'] += 1; c['趋同·多数对'] += maj_ok; c['趋同·一起错'] += not maj_ok
            oth0 = Counter(SIG[(m, k)] for m in pool if m != n and SIG[(m, k)] is not None)
            c['原=多数'] += bool(oth0) and SIG[(n, k)] is not None and SIG[(n, k)] == oth0.most_common(1)[0][0]
            c['唯一正解被关'] += a and not any(lab(m, k) for m in pool if m != n)
        tot.update(c)
        s0 = 100 * np.mean([lab(n, k) for k in keys]); s1 = 100 * np.mean([glab(n, k) for k in keys])
        print(f'   {n[:10]:<10} 单链 {s0:.2f}→{s1:.2f}  关门 {c["关"]:>3}:错→对 {c["错→对"]:>3} / 对→错 {c["对→错"]:>3}')
    t = tot
    print(f'   合计关门 {t["关"]}:错→对 {t["错→对"]} / 对→错 {t["对→错"]};答案=其余多数 原 {100*t["原=多数"]/max(t["关"],1):.1f}% → 门控后 {100*t["趋同"]/max(t["关"],1):.1f}%'
          f'(其中多数派对 {t["趋同·多数对"]} / 一起错 {t["趋同·一起错"]});原答案是池中唯一正解 {t["唯一正解被关"]}')
    nv = {k: vote(pool, GSIG, GF, glab, k) for k in keys}
    q = 100 * np.mean(list(nv.values())); im = 100 * np.mean([all(nv[k] for k in ks) for ks in D.values()])
    orc = 100 * np.mean([any(glab(n, k) for n in pool) for k in keys])
    w = sum(nv[k] and not base[k] for k in keys); l = sum(base[k] and not nv[k] for k in keys)
    print(f'   池:QM {q:.2f}({q-q0:+.2f})IM {im:.2f}({im-i0:+.2f});赢 {w} / 输 {l}(精度 {100*w/max(w+l,1):.0f}%);pass@8 {orc:.2f}({orc-orc0:+.2f})')
