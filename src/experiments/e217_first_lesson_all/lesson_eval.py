#!/usr/bin/env python3
"""e217:5 条 think 链首轮注入经验后的 train 评估。基准池 = e215 的 train 版(T1,槽 e055 = e216 选定的首轮经验 e055fp)。
逐链:首轮 / 追问 / 全量 原 → 经验版;池:各链单独替换、全部替换;对基准 赢 / 输、精度、库 5 折;门 = 精度 ≥71%、净 ≥ +3、无负折。"""
import json, os, random, sys
import numpy as np
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e202_post_checks', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e193_baserate']
import j5 as J
from transform_probe import run, canon
import anatomy as A
import labels as LB
E055 = sys.argv[1]
SUB = {'e055首轮池': E055, 'O·e170槽': 'e217_e170_first', '两步规划': 'e217_plan2_first', '链式改写v2': 'e217_chainrw_first',
       '编辑词表': 'e217_compedit_first', 'A7': 'e217_a7_first'}
d = J.build('train'); keys = d['keys']; P = d['P']; META = d['META']
fn = 'src/experiments/e193_baserate/nd_labels_train.json'; ND = json.load(open(fn))
miss = [r for r in SUB.values() if f'{r}|0|0' not in ND]
if miss: ND.update(LB.build('train', miss)); json.dump(ND, open(fn, 'w'))
X = {}
for n, r in SUB.items():
    for l in open(f'src/runs/{r}/traces.jsonl', encoding='utf-8'):
        t = json.loads(l); k = (str(t['dialog_id']), int(t['turn_id']))
        if k in META: X[(n, k)] = (t['pred_sql'] or '').strip()
with ProcessPoolExecutor(max_workers=24) as ex: RAW = dict(ex.map(run, sorted({(s, META[k]['db']) for (n, k), s in X.items()}), chunksize=64))
XS = {x: (canon(RAW[(s, META[x[1]]['db'])]) if RAW[(s, META[x[1]]['db'])] is not None else None) for x, s in X.items()}
XF = {x: float(A.E.SIGN @ A.E.form(s)) for x, s in X.items()}
xl = lambda n, k: ND[f'{SUB[n]}|{k[0]}|{k[1]}']
fk = [k for k in keys if k[1] == 0]; uk = [k for k in keys if k[1] > 0]
for n in SUB:
    o = lambda ks: 100 * np.mean([d['lab'](n, k) for k in ks]); e = lambda ks: 100 * np.mean([xl(n, k) for k in ks])
    print(f'{n:<10} 首轮 {o(fk):.2f}→{e(fk):.2f}  追问 {o(uk):.2f}→{e(uk):.2f}  全量 {o(keys):.2f}→{e(keys):.2f}')
D = defaultdict(list)
for k in keys: D[k[0]].append(k)
dbs = sorted({META[k]['db'] for k in keys}); rng = random.Random(0); rng.shuffle(dbs); fold = {db: i % 5 for i, db in enumerate(dbs)}
def vote(k, use):
    S = lambda n: XS[(n, k)] if n in use else d['SIG'][(n, k)]
    F = lambda n: XF[(n, k)] if n in use else d['FORM'][(n, k)]
    L = lambda n: xl(n, k) if n in use else d['lab'](n, k)
    g = defaultdict(list)
    for n in P:
        if S(n) is not None: g[S(n)].append(n)
    if not g: return L(P[0])
    b = max(g, key=lambda s: (len(g[s]), -min(P.index(x) for x in g[s])))
    return L(max(g[b], key=lambda x: (F(x), -P.index(x))))
base = {k: vote(k, {'e055首轮池'}) for k in keys}
q0 = 100 * np.mean(list(base.values())); i0 = 100 * np.mean([all(base[k] for k in ks) for ks in D.values()])
t1 = {k: vote(k, set()) for k in keys}
print(f'T1(train)QM {100*np.mean(list(t1.values())):.2f} / IM {100*np.mean([all(t1[k] for k in ks) for ks in D.values()]):.2f};'
      f'e215 基准 QM {q0:.2f} / IM {i0:.2f}')
others = [n for n in SUB if n != 'e055首轮池']
for name, use in [(f'+{n}', {'e055首轮池', n}) for n in others] + [('全部 5 条', set(SUB))]:
    v = {k: vote(k, use) for k in keys}
    w = sum(v[k] and not base[k] for k in keys); l = sum(base[k] and not v[k] for k in keys); f5 = [0] * 5
    for k in keys: f5[fold[META[k]['db']]] += (v[k] and not base[k]) - (base[k] and not v[k])
    ok = '过门' if w + l and 100 * w / (w + l) >= 71 and w - l >= 3 and min(f5) >= 0 else ''
    print(f'{name:<16} QM {100*np.mean(list(v.values())):.2f} IM {100*np.mean([all(v[k] for k in ks) for ks in D.values()]):.2f};'
          f'对 e215 赢 {w} / 输 {l}(精度 {100*w/max(w+l,1):.0f}%);折 {f5} {ok}')
