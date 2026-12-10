#!/usr/bin/env python3
"""e127 各池的多样性指标(收空层):QM-TS / oracle / 平均相同率 / 平均簇数 / 独票正解 / 首轮与追问轮分层。"""
import json, sys, itertools
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, 'src'); sys.path.insert(0, '.'); sys.path.insert(0, 'src/experiments/e112_single_decision')
from mtsql.common import bootstrap_paths; bootstrap_paths()
import ev as E
CH = json.load(open('src/experiments/reserve_pool/chan_eval.json', encoding='utf-8'))
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
N = len(R)
POOLS = {
 '现役 8 条(当前环境)': ['e115c_e055_local', 'e115g_e054_local', 'e115h_e056_local', 'e115i_e057_local', 'e121c_e005_local', 'e121d_e007_local', 'e121b_e020_local', 'e121e_nl_local'],
 '机制多样 8·检索槽原版': ['e115c_e055_local', 'e118a_plan2', 'e117b_edit', 'e115i_e057_local', 'e121c_e005_local', 'e121d_e007_local', 'e118b_rewrite', 'e118d_compedit'],
 '机制多样 8·检索槽首轮池': ['e115b_first_pool_form', 'e118a_plan2', 'e117b_edit', 'e120_e057_fp_embed', 'e121c_e005_local', 'e121d_e007_local', 'e118b_rewrite', 'e118d_compedit'],
 '同上·编辑式换成编辑式+展开': ['e115b_first_pool_form', 'e118a_plan2', 'e119a_edit_think', 'e120_e057_fp_embed', 'e121c_e005_local', 'e121d_e007_local', 'e118b_rewrite', 'e118d_compedit'],
}
KEYS = sorted({k for v in POOLS.values() for k in v})
sql = lambda k, t: CH[k]['sql'].get(str(t), '') or ''
ts = lambda k, t: bool(CH[k]['ts'].get(str(t), False))
def sj(a):
    s, db = a
    e = E.executor.run(s or '', db)
    if e.status != 'ok': return a, (None, None)
    rows = tuple(sorted(map(tuple, e.rows), key=repr)); cols = tuple(c.lower() for c in e.columns)
    return a, (((rows, len(cols)) if rows else ((), cols)), cols)
jobs = sorted({(sql(k, t), R[t]['db_id']) for k in KEYS for t in range(N)})
with ProcessPoolExecutor(max_workers=20) as ex: EXE = dict(ex.map(sj, jobs, chunksize=64))
SIG = lambda k, t: EXE[(sql(k, t), R[t]['db_id'])][0]
COL = lambda k, t: EXE[(sql(k, t), R[t]['db_id'])][1]
def pick(t, pool):
    g = defaultdict(list)
    for k in pool:
        if SIG(k, t) is not None: g[SIG(k, t)].append(k)
    if not g: return pool[0]
    s = max(g, key=lambda s: (len(g[s]), -min(pool.index(k) for k in g[s]))); mem = g[s]
    if len(mem) < 2: return mem[0]
    lv = [k for k in mem if COL(k, t) is not None]
    if len(lv) >= 2:
        top = Counter(COL(k, t) for k in lv).most_common(1)[0][0]; lv = [k for k in lv if COL(k, t) == top]
    else: lv = mem
    return max(lv, key=lambda k: (float(E.SIGN @ E.form(sql(k, t))), -pool.index(k)))
F0 = [t for t in range(N) if R[t]['turn_id'] == 0]; FF = [t for t in range(N) if R[t]['turn_id'] > 0]
print(f'{"池":<26}{"单链均值":>8}{"QM-TS":>8}{"首轮":>7}{"追问":>7}{"oracle":>8}{"相同率":>8}{"簇数":>6}{"独票正解":>8}')
for nm, pool in POOLS.items():
    q = {t: ts(pick(t, pool), t) for t in range(N)}
    orc = 100 * sum(any(ts(k, t) for k in pool) for t in range(N)) / N
    ag = sum(sum(1 for t in range(N) if SIG(a, t) is not None and SIG(a, t) == SIG(b, t)) / N for a, b in itertools.combinations(pool, 2)) / 28
    ncl = sum(len({SIG(k, t) for k in pool if SIG(k, t) is not None}) for t in range(N)) / N
    solo = sum(1 for t in range(N) if sum(ts(k, t) for k in pool) == 1)
    single = sum(100 * sum(ts(k, t) for t in range(N)) / N for k in pool) / 8
    f = lambda idx: 100 * sum(q[t] for t in idx) / len(idx)
    print(f'{nm:<28}{single:>8.2f}{f(range(N)):>8.2f}{f(F0):>7.2f}{f(FF):>7.2f}{orc:>8.2f}{100*ag:>7.1f}%{ncl:>6.2f}{solo:>8}')
