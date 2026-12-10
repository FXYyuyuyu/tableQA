#!/usr/bin/env python3
"""Q1:把池里某一槽换成"同一路线的另一次抽样",池分会变多少?——单槽重掷的池级噪声带。
层次 = 收空版选择(离线,给定候选文件后完全确定)。"""
import json, sys, itertools
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, 'src'); sys.path.insert(0, '.'); sys.path.insert(0, 'src/experiments/e112_single_decision')
from mtsql.common import bootstrap_paths; bootstrap_paths()
import ev as E
CH = json.load(open('src/experiments/reserve_pool/chan_eval.json', encoding='utf-8'))
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
N = len(R)
POOL = ['e115b_first_pool_form', 'e118a_plan2', 'e117b_edit', 'e120_e057_fp_embed',
        'e121c_e005_local', 'e121d_e007_local', 'e118b_rewrite', 'e118d_compedit']   # = e127
# 同路线的其他抽样(提示词相同)
REDRAW = {0: ['e129a_e055fp_nothinkhist'], 3: ['e129b_e057fp_nothinkhist', 'e130a_e057fp_keeplast1',
         'e130d_e057fp_think400', 'e134b_e057fp_replica'], 7: ['e129c_compedit_nothinkhist', 'e136b_compedit_draw3']}
# 真机制替换(对照)
MECH = {7: [('槽7→可见推理历史', 'e136a_compedit_visible_reason')], 6: [('B 链式+上轮SQL', 'e132b_chainrw_prevsql'), ('A 链式', 'e132a_chainrw'),
            ('C B+示例', 'e133c_chainrw_demos'), ('D B+清单', 'e135a_chainrw_checklist')]}
KEYS = sorted(set(POOL) | {v for vs in REDRAW.values() for v in vs} | {k for vs in MECH.values() for _, k in vs})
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
FR = {}
def frm(k, t):
    if (k, t) not in FR: FR[(k, t)] = float(E.SIGN @ E.form(sql(k, t)))
    return FR[(k, t)]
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
    return max(lv, key=lambda k: (frm(k, t), -pool.index(k)))
qm = lambda pool: 100 * sum(ts(pick(t, pool), t) for t in range(N)) / N
DLG = defaultdict(list)
for t, r in enumerate(R): DLG[str(r['dialog_id'])].append(t)
im = lambda pool: 100 * sum(all(ts(pick(t, pool), t) for t in v) for v in DLG.values()) / len(DLG)
base_q, base_i = qm(POOL), im(POOL)
print(f'基准池(e127 组成):QM-TS {base_q:.2f}  IM-TS {base_i:.2f}\n')
print('(A) 把某一槽换成【同路线的另一次抽样】(提示词相同,纯重掷):')
ds = []
for slot, alts in REDRAW.items():
    for a in alts:
        p = list(POOL); p[slot] = a
        q, i = qm(p), im(p); ds.append(q - base_q)
        print(f'  槽{slot} {POOL[slot]:<24} → {a:<28} QM {q:6.2f}({q-base_q:+5.2f})  IM {i:5.2f}({i-base_i:+5.2f})')
import statistics as st
print(f'  ⇒ 单槽重掷的池级波动:均值 {st.mean(ds):+.2f},标准差 {st.pstdev(ds):.2f},范围 [{min(ds):+.2f}, {max(ds):+.2f}]')
print('\n(B) 把槽6(问题展开)换成【真正不同的路线】:')
for slot, alts in MECH.items():
    for nm, a in alts:
        p = list(POOL); p[slot] = a
        q, i = qm(p), im(p)
        print(f'  槽{slot} 问题展开 → {nm:<16} QM {q:6.2f}({q-base_q:+5.2f})  IM {i:5.2f}({i-base_i:+5.2f})')
