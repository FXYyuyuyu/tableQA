#!/usr/bin/env python3
"""e209 (4) 4 条结构化链都带经验库;争议门控(T1 原池胜出票 ≤k)下这些链用经验版输出,其余轮用原输出。离线近似,train 官方口径。"""
import json, os, random, sys
import numpy as np
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e202_post_checks', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e193_baserate']
import j5 as J
from transform_probe import run, canon
import anatomy as A
import labels as LB
LR = {k: v for k, v in {'O·e170槽': 'e208_e170_lesson', 'e055首轮池': 'e209_e055fp_lesson', 'e005': 'e209_e005_lesson', '编辑词表': 'e209_compedit_lesson'}.items() if k not in os.environ.get('DROP', '').split(',')}
d = J.build('train'); keys = d['keys']; P = d['P']; META = d['META']
fn = 'src/experiments/e193_baserate/nd_labels_train.json'; ND = json.load(open(fn))
miss = [r for r in LR.values() if f'{r}|0|0' not in ND]
if miss: ND.update(LB.build('train', miss)); json.dump(ND, open(fn, 'w'))
LS = {}
for n, r in LR.items():
    for l in open(f'src/runs/{r}/traces.jsonl', encoding='utf-8'):
        t = json.loads(l); k = (str(t['dialog_id']), int(t['turn_id']))
        if k in META: LS[(n, k)] = (t['pred_sql'] or '').strip()
with ProcessPoolExecutor(max_workers=24) as ex: RAW = dict(ex.map(run, sorted({(s, META[k[1]]['db'] if False else META[k]['db']) for (n, k), s in LS.items()}), chunksize=64))
LSIG = {x: (canon(RAW[(s, META[x[1]]['db'])]) if RAW[(s, META[x[1]]['db'])] is not None else None) for x, s in LS.items()}
LFORM = {x: float(A.E.SIGN @ A.E.form(s)) for x, s in LS.items()}
llab = lambda n, k: ND[f'{LR[n]}|{k[0]}|{k[1]}']
for n in LR:
    print(f'{n}:单链 原 {100*np.mean([d["lab"](n, k) for k in keys]):.2f} → 经验版 {100*np.mean([llab(n, k) for k in keys]):.2f}')
D = defaultdict(list)
for k in keys: D[k[0]].append(k)
dbs = sorted({META[k]['db'] for k in keys}); rng = random.Random(0); rng.shuffle(dbs); fold = {db: i % 5 for i, db in enumerate(dbs)}
def winv(k):
    g = Counter(d['SIG'][(n, k)] for n in P if d['SIG'][(n, k)] is not None); return g.most_common(1)[0][1] if g else 0
def vote(k, use):
    S = lambda n: LSIG[(n, k)] if use and n in LR else d['SIG'][(n, k)]
    F = lambda n: LFORM[(n, k)] if use and n in LR else d['FORM'][(n, k)]
    L = lambda n: llab(n, k) if use and n in LR else d['lab'](n, k)
    g = defaultdict(list)
    for n in P:
        if S(n) is not None: g[S(n)].append(n)
    if not g: return L(P[0])
    b = max(g, key=lambda s: (len(g[s]), -min(P.index(x) for x in g[s])))
    return L(max(g[b], key=lambda x: (F(x), -P.index(x))))
base = {k: vote(k, False) for k in keys}
for kmax in (8, 7, 6, 5, 4):
    v = {k: vote(k, winv(k) <= kmax) for k in keys}
    w = sum(v[k] and not base[k] for k in keys); l = sum(base[k] and not v[k] for k in keys); f5 = [0] * 5
    for k in keys: f5[fold[META[k]['db']]] += (v[k] and not base[k]) - (base[k] and not v[k])
    ok = '过门' if w + l and 100 * w / (w + l) >= 71 and w - l >= 3 and min(f5) >= 0 else ''
    print(f'胜出票 ≤{kmax}:QM {100*np.mean(list(base.values())):.2f} → {100*np.mean(list(v.values())):.2f};IM {100*np.mean([all(base[k] for k in ks) for ks in D.values()]):.2f} → '
          f'{100*np.mean([all(v[k] for k in ks) for ks in D.values()]):.2f};赢 {w} / 输 {l}(精度 {100*w/max(w+l,1):.0f}%);折 {f5} {ok}')
