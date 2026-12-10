#!/usr/bin/env python3
"""e124-③:承接关系级投票能否改选?train 上先算盈亏线(J5)。
选择层模拟 = 执行签名聚类取最大簇(与部署同族,5 路线池)。"""
import json, os, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, 'src'); sys.path.insert(0, '.'); sys.path.insert(0, 'src/experiments/e112_single_decision')
from mtsql.common import bootstrap_paths; bootstrap_paths()
import ev as E
from mtsql.data.loader import load_dialogues
HERE = os.path.dirname(os.path.abspath(__file__))
REC = json.load(open(f'{HERE}/increment2_train.json'))
D = load_dialogues('sparc', 'train')
TRUNS = ['e024_train_mining', 'e038a_train_e008a', 'e038b_train_e020', 'e038c_train_e005', 'e031_e014_train']
cand = defaultdict(dict)
for rn in TRUNS:
    for l in open(f'src/runs/{rn}/traces.jsonl', encoding='utf-8'):
        t = json.loads(l); cand[rn][(int(t['dialog_id']), int(t['turn_id']))] = t['pred_sql'] or ''
def run(a):
    s, db = a
    e = E.executor.run(s or '', db)
    if e.status != 'ok': return a, None
    rows = tuple(sorted(map(tuple, e.rows), key=repr)); cols = tuple(c.lower() for c in e.columns)
    return a, ((rows, len(cols)) if rows else ((), cols))
jobs = sorted({(cand[rn][k], D[k[0]]['database_id']) for rn in TRUNS for k in cand[rn]}
              | {(d['interaction'][j]['query'], d['database_id']) for d in D for j in range(len(d['interaction']))})
with ProcessPoolExecutor(max_workers=24) as ex: EXE = dict(ex.map(run, jobs, chunksize=64))
REL = {(r['di'], r['j'], r['rn']): r for r in REC}
TURNS = sorted({(r['di'], r['j']) for r in REC})
def gold_sig(di, j):
    d = D[di]; return EXE.get((d['interaction'][j]['query'], d['database_id']))
stat = defaultdict(lambda: [0, 0]); sw = defaultdict(lambda: [0, 0])
n_fire = n_turn = 0
for di, j in TURNS:
    db = D[di]['database_id']; gs = gold_sig(di, j)
    if gs is None: continue
    n_turn += 1
    cs = [(rn, cand[rn][(di, j)], EXE.get((cand[rn][(di, j)], db)), REL.get((di, j, rn))) for rn in TRUNS if (di, j) in cand[rn]]
    cs = [c for c in cs if c[3] is not None]
    if len(cs) < 3: continue
    g = defaultdict(list)
    for c in cs:
        if c[2] is not None: g[c[2]].append(c)
    if not g: continue
    win_sig = max(g, key=lambda s: len(g[s])); win = g[win_sig][0]
    ok = (win[2] == gs)
    cc = Counter(c[3]['cl'] for c in cs); top, ntop = cc.most_common(1)[0]
    uniq = cc[win[3]['cl']] == 1
    stat[('胜者关系唯一' if uniq else '胜者关系非唯一')][0] += ok
    stat[('胜者关系唯一' if uniq else '胜者关系非唯一')][1] += 1
    if uniq and ntop >= 2:
        n_fire += 1
        alt = [c for c in cs if c[3]['cl'] == top and c[2] is not None]
        if alt:
            a = max(alt, key=lambda c: len(g[c[2]]))
            sw['改选后正确'][0] += (a[2] == gs); sw['改选后正确'][1] += 1
            sw['原胜者正确'][0] += ok; sw['原胜者正确'][1] += 1
print(f'train 追问轮 {n_turn} 轮(≥3 候选)')
for k, (c, n) in stat.items(): print(f'  {k:<14} {n:>6} 轮  胜者正确率 {100*c/n:5.1f}%')
c1, n1 = sw['原胜者正确']; c2, n2 = sw['改选后正确']
if n1:
    print(f'\n开火(胜者关系唯一 且 存在 ≥2 票的多数关系):{n_fire} 轮 = {100*n_fire/n_turn:.1f}%')
    print(f'  盈亏线(开火轮上原胜者正确率) {100*c1/n1:5.1f}%')
    print(f'  改选到多数关系的候选后    {100*c2/n2:5.1f}%   净 {c2-c1:+d} 轮 / {n2} 轮')
