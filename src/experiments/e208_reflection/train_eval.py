#!/usr/bin/env python3
"""e208 train 评估:经验链(e208_e170_lesson)单链 vs e170;替换 T1 池 e170 槽:对 T1 赢 / 输、精度、库 5 折;e198 错误类上的改对。"""
import json, os, random, sys
import numpy as np
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e202_post_checks', 'src/experiments/e193_baserate', 'src/experiments/e149_oracle_anatomy']
import j5 as J
from transform_probe import run, canon
import anatomy as A
import labels as LB

RUN = sys.argv[1] if len(sys.argv) > 1 else 'e208_e170_lesson'
d = J.build('train'); keys = d['keys']; P = d['P']; META = d['META']
ND = json.load(open('src/experiments/e193_baserate/nd_labels_train.json'))
if f'{RUN}|0|0' not in ND: ND.update(LB.build('train', [RUN])); json.dump(ND, open('src/experiments/e193_baserate/nd_labels_train.json', 'w'))
for l in open(f'src/runs/{RUN}/traces.jsonl', encoding='utf-8'):
    t = json.loads(l); k = (str(t['dialog_id']), int(t['turn_id']))
    if k in META: d['SQ'][('L', k)] = (t['pred_sql'] or '').strip()
with ProcessPoolExecutor(max_workers=24) as ex: RAW = dict(ex.map(run, sorted({(d['SQ'][('L', k)], META[k]['db']) for k in keys}), chunksize=64))
for k in keys:
    r = RAW[(d['SQ'][('L', k)], META[k]['db'])]; d['SIG'][('L', k)] = canon(r) if r is not None else None
    d['FORM'][('L', k)] = float(A.E.SIGN @ A.E.form(d['SQ'][('L', k)]))
lab0 = d['lab']; lab = lambda n, k: ND[f'{RUN}|{k[0]}|{k[1]}'] if n == 'L' else lab0(n, k)
uk = [k for k in keys if k[1] > 0]; fk = [k for k in keys if k[1] == 0]
for n in ('O·e170槽', 'L'):
    print(f'{n}:单链 {100*np.mean([lab(n, k) for k in keys]):.2f}(首轮 {100*np.mean([lab(n, k) for k in fk]):.2f} / 追问 {100*np.mean([lab(n, k) for k in uk]):.2f})')
a = sum(lab('L', k) and not lab('O·e170槽', k) for k in keys); b = sum(lab('O·e170槽', k) and not lab('L', k) for k in keys)
same = np.mean([d['SIG'][('L', k)] == d['SIG'][('O·e170槽', k)] for k in keys])
print(f'经验链 vs e170 逐轮:改对 {a} / 改错 {b};与 e170 结果相同率 {100*same:.1f}%')
D = defaultdict(list)
for k in keys: D[k[0]].append(k)
dbs = sorted({META[k]['db'] for k in keys}); rng = random.Random(0); rng.shuffle(dbs); fold = {db: i % 5 for i, db in enumerate(dbs)}
def vote(Pl, k):
    g = defaultdict(list)
    for n in Pl:
        if d['SIG'][(n, k)] is not None: g[d['SIG'][(n, k)]].append(n)
    if not g: return lab(Pl[0], k)
    bb = max(g, key=lambda s: (len(g[s]), -min(Pl.index(x) for x in g[s])))
    return lab(max(g[bb], key=lambda x: (d['FORM'][(x, k)], -Pl.index(x))), k)
base = {k: vote(P, k) for k in keys}
for name, Pl in (('经验链替换 e170 槽', ['L' if n == 'O·e170槽' else n for n in P]), ('经验链作第 9 条', P + ['L'])):
    v = {k: vote(Pl, k) for k in keys}
    w = sum(v[k] and not base[k] for k in keys); l = sum(base[k] and not v[k] for k in keys); fn = [0] * 5
    for k in keys: fn[fold[META[k]['db']]] += (v[k] and not base[k]) - (base[k] and not v[k])
    print(f'{name}:QM {100*np.mean(list(base.values())):.2f} → {100*np.mean(list(v.values())):.2f};IM {100*np.mean([all(base[k] for k in ks) for ks in D.values()]):.2f} → '
          f'{100*np.mean([all(v[k] for k in ks) for ks in D.values()]):.2f};赢 {w} / 输 {l}(精度 {100*w/max(w+l,1):.0f}%);折 {fn}')
C = [json.loads(l) for l in open('src/experiments/e198_error_driven/cases_train.jsonl', encoding='utf-8')]
CAT = {'投影': {'投影列多', '投影列少', '投影列不同', 'SELECT 多聚合'}, '条件/取值': {'条件少', '条件多', '条件改(值/运算)'}, '继承': {'继承丢失', '继承多余'}, '表': {'表多', '表少'}}
for t in ('SEL', 'GEN'):
    S = [c for c in C if c['type'] == t]
    print(f'{t}:' + ';'.join(f'{cat} {len([c for c in S if set(c["diff"]) & ds])} 轮 e170 对 {sum(lab("O·e170槽", tuple(c["key"])) for c in S if set(c["diff"]) & ds)} / 经验链对 {sum(lab("L", tuple(c["key"])) for c in S if set(c["diff"]) & ds)}' for cat, ds in CAT.items()))
