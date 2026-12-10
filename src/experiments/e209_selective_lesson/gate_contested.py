#!/usr/bin/env python3
"""e209 (3) 按池子本轮争议程度门控(推理时可得、不看 gold):T1 池本轮胜出票数 ≤ k(其余 7 链 + e170 本身)时用经验链输出,否则 e170 原输出。
离线近似(忽略历史变化):单链 改对 / 改错;替换 T1 池 e170 槽后的池级 赢 / 输 / 折。"""
import json, os, random, sys
import numpy as np
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e202_post_checks', 'src/experiments/e149_oracle_anatomy']
import j5 as J
from transform_probe import run, canon
import anatomy as A
d = J.build('train'); keys = d['keys']; P = d['P']; META = d['META']
ND = json.load(open('src/experiments/e193_baserate/nd_labels_train.json'))
for l in open('src/runs/e208_e170_lesson/traces.jsonl', encoding='utf-8'):
    t = json.loads(l); k = (str(t['dialog_id']), int(t['turn_id']))
    if k in META: d['SQ'][('L', k)] = (t['pred_sql'] or '').strip()
with ProcessPoolExecutor(max_workers=24) as ex: RAW = dict(ex.map(run, sorted({(d['SQ'][('L', k)], META[k]['db']) for k in keys}), chunksize=64))
for k in keys:
    r = RAW[(d['SQ'][('L', k)], META[k]['db'])]; d['SIG'][('L', k)] = canon(r) if r is not None else None
    d['FORM'][('L', k)] = float(A.E.SIGN @ A.E.form(d['SQ'][('L', k)]))
lab = lambda n, k: ND[f'e208_e170_lesson|{k[0]}|{k[1]}'] if n == 'L' else d['lab'](n, k)
D = defaultdict(list)
for k in keys: D[k[0]].append(k)
dbs = sorted({META[k]['db'] for k in keys}); rng = random.Random(0); rng.shuffle(dbs); fold = {db: i % 5 for i, db in enumerate(dbs)}
def winv(k):
    g = Counter(d['SIG'][(n, k)] for n in P if d['SIG'][(n, k)] is not None); return g.most_common(1)[0][1] if g else 0
def vote(Pl, S, F, k, L):
    g = defaultdict(list)
    for n in Pl:
        if S(n, k) is not None: g[S(n, k)].append(n)
    if not g: return L(Pl[0], k)
    b = max(g, key=lambda s: (len(g[s]), -min(Pl.index(x) for x in g[s])))
    return L(max(g[b], key=lambda x: (F(x, k), -Pl.index(x))), k)
S0 = lambda n, k: d['SIG'][(n, k)]; F0 = lambda n, k: d['FORM'][(n, k)]
base = {k: vote(P, S0, F0, k, lab) for k in keys}
for kmax in (8, 7, 6, 5, 4):
    G = {k for k in keys if winv(k) <= kmax}
    use = lambda k: 'L' if k in G else 'O·e170槽'
    w1 = sum(lab('L', k) and not lab('O·e170槽', k) for k in G); l1 = sum(lab('O·e170槽', k) and not lab('L', k) for k in G)
    S1 = lambda n, k: d['SIG'][(use(k), k)] if n == 'O·e170槽' else d['SIG'][(n, k)]
    F1 = lambda n, k: d['FORM'][(use(k), k)] if n == 'O·e170槽' else d['FORM'][(n, k)]
    L1 = lambda n, k: lab(use(k), k) if n == 'O·e170槽' else lab(n, k)
    v = {k: vote(P, S1, F1, k, L1) for k in keys}
    w = sum(v[k] and not base[k] for k in keys); l = sum(base[k] and not v[k] for k in keys); fn = [0] * 5
    for k in keys: fn[fold[META[k]['db']]] += (v[k] and not base[k]) - (base[k] and not v[k])
    print(f'胜出票 ≤{kmax}:门控轮 {len(G)}({100*len(G)/len(keys):.0f}%);单链 改对 {w1} / 改错 {l1};池 QM {100*np.mean(list(v.values())):.2f}(基 {100*np.mean(list(base.values())):.2f})'
          f' IM {100*np.mean([all(v[k] for k in ks) for ks in D.values()]):.2f};赢 {w} / 输 {l};折 {fn}')
