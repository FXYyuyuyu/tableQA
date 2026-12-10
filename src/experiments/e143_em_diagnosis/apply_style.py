#!/usr/bin/env python3
"""e143-f:在部署提交的执行簇内,用 train 学到的写法偏好挑代表(不改变原库执行结果)。"""
import json, os, sys, pickle
import numpy as np
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src'); sys.path.insert(0, 'src/experiments/e112_single_decision')
sys.path.insert(0, 'src/experiments/e143_em_diagnosis')
from mtsql.common import bootstrap_paths; bootstrap_paths()
import ev as E
from style_train import feat
M = pickle.load(open('src/experiments/e143_em_diagnosis/style_model.pkl', 'rb'))
def score(s):
    f = feat(s)
    if f is None: return -1e9
    return float(M['clf'].decision_function(((np.array([f]) - M['mu']) / M['sd']))[0])
CH = json.load(open('src/experiments/reserve_pool/chan_eval.json', encoding='utf-8'))
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
N = len(R)
src, pool, out = sys.argv[1], sys.argv[2].split(','), sys.argv[3]
pred = [l.strip() for blk in open(src, encoding='utf-8').read().split('\n\n') for l in blk.strip().split('\n') if l.strip()]
sql = lambda k, t: CH[k]['sql'].get(str(t), '') or ''
def sj(a):
    s, db = a
    e = E.executor.run(s or '', db)
    if e.status != 'ok': return a, None
    return a, (tuple(sorted(map(tuple, e.rows), key=repr)), len(e.columns))
jobs = sorted({(sql(k, t), R[t]['db_id']) for k in pool for t in range(N)} | {(pred[t], R[t]['db_id']) for t in range(N)})
with ProcessPoolExecutor(max_workers=20) as ex: EXE = dict(ex.map(sj, jobs, chunksize=64))
new = []; changed = 0
for t in range(N):
    ps = EXE[(pred[t], R[t]['db_id'])]
    cands = [pred[t]] + ([sql(k, t) for k in pool if ps is not None and EXE[(sql(k, t), R[t]['db_id'])] == ps])
    cands = list(dict.fromkeys(c for c in cands if c))
    best = max(cands, key=lambda s: (score(s), s == pred[t]))
    changed += best != pred[t]; new.append(best)
by = {}
for r, s in zip(R, new): by.setdefault(int(r['dialog_id']), {})[r['turn_id']] = s
with open(out, 'w', encoding='utf-8') as f:
    for i in range(max(by) + 1):
        if i > 0: f.write('\n')
        for j in sorted(by.get(i, {})): f.write(by[i][j] + '\n')
print(f'簇内换代表 {changed} 轮,写出 {out}')
