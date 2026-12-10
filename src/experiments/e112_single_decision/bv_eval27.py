#!/usr/bin/env python3
"""e112 第二阶段 G5:27B 池(收空版选择;B 采纳时加 R4 与簇内代表偏好)上的先桥接、后验证复核。
依赖 deploy_bv.json(B / BV 判定与启用规则),不参与调参。"""
import json, os, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ev as E
import bv as B
import numpy as np
from t2sql.genutil import ex_correct

DEP = json.load(open(os.path.join(HERE, 'deploy_bv.json'), encoding='utf-8'))
if not DEP['BV_PASS']:
    print('BV 未上 dev,无需 27B 复核'); sys.exit(0)
USE_R4 = DEP['B_PASS']; RULES = set(DEP['BV_RULES'])
CELLS = {tuple(c) for c in json.load(open(os.path.join(HERE, 'calib_train.json'), encoding='utf-8'))['ON']['inherit_cells']}
R = [json.loads(l) for l in open('src/experiments/e103_newpool/cache27.jsonl', encoding='utf-8')]
N = len(R); DLG = np.array([int(r['dialog_id']) for r in R])
RS = [[E.r4_repair(c['sql'] or '', r['db_id']) if USE_R4 else (c['sql'] or '', False) for c in r['cands']] for r in R]


def ex_job(a): return a, E.exsig(*a)
def ts_job(a): return a, bool(ex_correct(*a))


jobs = sorted({(s, r['db_id']) for r, rs in zip(R, RS) for s, _ in rs})
tj = sorted({(s, r['gold'], r['db_id']) for r, rs in zip(R, RS) for s, ch in rs if ch})
with ProcessPoolExecutor(max_workers=20) as ex:
    EX = dict(ex.map(ex_job, jobs, chunksize=32)); TSX = dict(ex.map(ts_job, tj, chunksize=4))
SQ, TS, W, J = [], [], [], []
for t, r in enumerate(R):
    sq = [s for s, _ in RS[t]]; rep = [ch for _, ch in RS[t]]
    ts = [TSX[(s, r['gold'], r['db_id'])] if ch else bool(c['ts']) for (s, ch), c in zip(RS[t], r['cands'])]
    SIG = [None if EX[(s, r['db_id'])] is None else EX[(s, r['db_id'])][0] for s in sq]
    COL = [None if EX[(s, r['db_id'])] is None else EX[(s, r['db_id'])][1] for s in sq]
    FRM = [float(E.SIGN @ E.form(s)) for s in sq]
    g = defaultdict(list)
    for i, s in enumerate(SIG):
        if s is not None: g[s].append(i)
    def pick(mem):
        un = [i for i in mem if not rep[i]] if USE_R4 else mem
        return E.rep_of(un or mem, COL, FRM)
    if not g: w, j = 0, None
    else:
        order = sorted(g, key=lambda s: (len(g[s]), -min(g[s])), reverse=True)
        w = pick(g[order[0]]); j = pick(g[order[1]]) if len(order) >= 2 else None
    SQ.append(sq); TS.append(ts); W.append(w); J.append(j)
OK0 = np.array([TS[t][W[t]] for t in range(N)])
POS = {(r['dialog_id'], r['turn_id']): t for t, r in enumerate(R)}
DQ = defaultdict(dict)
for r in R: DQ[r['dialog_id']][r['turn_id']] = r['question']
bj = []
for t, r in enumerate(R):
    if J[t] is None: continue
    tp = POS.get((r['dialog_id'], r['turn_id'] - 1))
    qs = ' || '.join(DQ[r['dialog_id']][k].lower() for k in sorted(DQ[r['dialog_id']]) if k <= r['turn_id'])
    bj.append((t, SQ[t][W[t]], SQ[t][J[t]], r['db_id'], qs, SQ[tp][W[tp]] if tp is not None else None))
with ProcessPoolExecutor(max_workers=20) as ex:
    BR = dict(ex.map(B.bridge, bj, chunksize=2))
OK1 = OK0.copy(); stat = defaultdict(Counter)
for t, w_, j_, db, qs, prev in bj:
    br = BR.get(t)
    if br is None: continue
    vt = B.vote(br, w_, j_, db, R[t]['question'], qs, prev, CELLS)
    if vt is None: continue
    name, s = vt; wo, jo = bool(TS[t][W[t]]), bool(TS[t][J[t]])
    stat[name]['投次簇' if s > 0 else '投胜出'] += 1
    if s > 0 and name in RULES:
        OK1[t] = jo; stat[name]['修好' if jo and not wo else ('改坏' if wo and not jo else '无影响')] += 1


def qm_im(ok):
    d = defaultdict(list)
    for v, g_ in zip(ok, DLG): d[g_].append(v)
    return 100 * ok.mean(), 100 * np.mean([all(v) for v in d.values()])


q0, i0 = qm_im(OK0); q1, i1 = qm_im(OK1)
fix = int((OK1 & ~OK0).sum()); brk = int((~OK1 & OK0).sum())
print(f'27B 基线(R4={USE_R4},代表偏好={USE_R4})QM-TS {q0:.2f} IM-TS {i0:.2f}')
for k, c in stat.items(): print(f'  {k:<14} ' + '  '.join(f'{a} {b}' for a, b in c.items()))
print(f'27B BV:QM-TS {q0:.2f} → {q1:.2f}({q1-q0:+.2f})  IM-TS {i0:.2f} → {i1:.2f}  修好 {fix} / 改坏 {brk}  → G5 {"PASS" if q1 >= q0 else "FAIL"}')
json.dump(dict(use_r4=USE_R4, qm0=q0, qm1=q1, im0=i0, im1=i1, fix=fix, brk=brk, G5=bool(q1 >= q0), stat={k: dict(v) for k, v in stat.items()}),
          open(os.path.join(HERE, 'bv27.json'), 'w'), ensure_ascii=False, indent=1)
