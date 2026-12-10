#!/usr/bin/env python3
"""e131-b:池内正解簇票数 ≥4 却没选中的轮,到底输在哪一步。"""
import json, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, 'src'); sys.path.insert(0, '.'); sys.path.insert(0, 'src/experiments/e112_single_decision')
from mtsql.common import bootstrap_paths; bootstrap_paths()
import ev as E
from t2sql.genutil import ex_correct
CH = json.load(open('src/experiments/reserve_pool/chan_eval.json', encoding='utf-8'))
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
N = len(R)
POOL = ['e115b_first_pool_form', 'e118a_plan2', 'e117b_edit', 'e120_e057_fp_embed',
        'e121c_e005_local', 'e121d_e007_local', 'e118b_rewrite', 'e129c_compedit_nothinkhist']
ts = lambda k, t: bool(CH[k]['ts'].get(str(t), False))
sql = lambda k, t: CH[k]['sql'].get(str(t), '') or ''
pred = [l.strip() for blk in open('src/experiments/e130_partial_history/pred_e130_best.sql', encoding='utf-8').read().split('\n\n') for l in blk.strip().split('\n') if l.strip()]
def chk(a):
    s, g, db = a
    try: return a, bool(ex_correct(s, g, db))
    except Exception: return a, False
jobs = sorted({(pred[t], R[t]['gold'], R[t]['db_id']) for t in range(N)})
with ProcessPoolExecutor(max_workers=20) as ex: OK = dict(ex.map(chk, jobs, chunksize=32))
ok = [OK[(pred[t], R[t]['gold'], R[t]['db_id'])] for t in range(N)]
def sj(a):
    s, db = a
    e = E.executor.run(s or '', db)
    if e.status != 'ok': return a, None
    rows = tuple(sorted(map(tuple, e.rows), key=repr)); cols = tuple(c.lower() for c in e.columns)
    return a, ((rows, len(cols)) if rows else ((), cols))
jobs2 = sorted({(sql(k, t), R[t]['db_id']) for k in POOL for t in range(N)} | {(pred[t], R[t]['db_id']) for t in range(N)})
with ProcessPoolExecutor(max_workers=20) as ex: EXE = dict(ex.map(sj, jobs2, chunksize=64))
sig = lambda s, t: EXE[(s, R[t]['db_id'])]
cat = Counter(); samples = []
for t in range(N):
    if ok[t]: continue
    g = defaultdict(list)
    for k in POOL:
        if sig(sql(k, t), t) is not None: g[sig(sql(k, t), t)].append(k)
    good = [(len(m), s) for s, m in g.items() if any(ts(k, t) for k in m)]
    if not good: continue
    nv, gs = max(good)
    top = max((len(m) for m in g.values()), default=0)
    ps = sig(pred[t], t)
    if nv >= 4:
        if ps == gs: c = f'提交的 SQL 与正解同签名但 test-suite 判错(代表挑错)'
        elif nv == top: c = '正解簇是最大簇,却被机制(路由/R4/回退/剪枝)改走'
        else: c = f'正解簇 {nv} 票 < 最大簇 {top} 票'
        cat[c] += 1
        if len(samples) < 6: samples.append((t, nv, top, c))
    else:
        cat[f'正解簇 {nv} 票(少数派)'] += 1
for k, v in sorted(cat.items(), key=lambda kv: -kv[1]): print(f'  {v:>4}  {k}')
print('\n样例(轮号, 正解票数, 最大簇票数):')
for t, nv, top, c in samples:
    print(f'  轮{t} d{R[t]["dialog_id"]}-{R[t]["turn_id"]} 正解{nv}/最大{top} | {c}')
    print(f'     问句: {R[t]["question"][:70]}')
    print(f'     提交: {pred[t][:100]}')
    print(f'     gold: {R[t]["gold"][:100]}')
