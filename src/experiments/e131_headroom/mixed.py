#!/usr/bin/env python3
"""e131-c:胜出簇里"原库同签名但 test-suite 判定不同"的轮有多少(簇内代表选择的基率与上限)。"""
import json, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, 'src'); sys.path.insert(0, '.'); sys.path.insert(0, 'src/experiments/e112_single_decision')
from mtsql.common import bootstrap_paths; bootstrap_paths()
import ev as E
CH = json.load(open('src/experiments/reserve_pool/chan_eval.json', encoding='utf-8'))
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
N = len(R)
POOL = ['e115b_first_pool_form', 'e118a_plan2', 'e117b_edit', 'e120_e057_fp_embed',
        'e121c_e005_local', 'e121d_e007_local', 'e118b_rewrite', 'e129c_compedit_nothinkhist']
ts = lambda k, t: bool(CH[k]['ts'].get(str(t), False))
sql = lambda k, t: CH[k]['sql'].get(str(t), '') or ''
def sj(a):
    s, db = a
    e = E.executor.run(s or '', db)
    if e.status != 'ok': return a, None
    rows = tuple(sorted(map(tuple, e.rows), key=repr)); cols = tuple(c.lower() for c in e.columns)
    return a, ((rows, len(cols)) if rows else ((), cols))
jobs = sorted({(sql(k, t), R[t]['db_id']) for k in POOL for t in range(N)})
with ProcessPoolExecutor(max_workers=20) as ex: EXE = dict(ex.map(sj, jobs, chunksize=64))
sig = lambda k, t: EXE[(sql(k, t), R[t]['db_id'])]
n_mixed = n_mixed_top = 0; sizes = Counter(); best = 0
for t in range(N):
    g = defaultdict(list)
    for k in POOL:
        if sig(k, t) is not None: g[sig(k, t)].append(k)
    if not g: continue
    mixed = [s for s, m in g.items() if len({ts(k, t) for k in m}) > 1]
    if mixed: n_mixed += 1
    top = max(g.items(), key=lambda kv: (len(kv[1]), -min(POOL.index(k) for k in kv[1])))
    if len({ts(k, t) for k in top[1]}) > 1:
        n_mixed_top += 1; sizes[len(top[1])] += 1
        best += 1
print(f'全部 {N} 轮中:')
print(f'  存在"同签名但 TS 判定不同"的簇的轮 {n_mixed}({100*n_mixed/N:.1f}%)')
print(f'  **胜出簇本身就是混合簇**的轮 {n_mixed_top}({100*n_mixed_top/N:.1f}%)—— 簇内代表选择的全部作用域')
print(f'  这些轮的胜出簇规模分布:' + ' '.join(f'{k}票:{v}' for k, v in sorted(sizes.items())))
print(f'  完美代表选择的上限 = 在这 {n_mixed_top} 轮里全选对')
