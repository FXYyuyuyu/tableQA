#!/usr/bin/env python3
"""e146-C:当前确定性最优池的留一对照(收空层)+ 每条候选的"独有贡献"与错误相关性。"""
import json, sys, itertools
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, 'src'); sys.path.insert(0, '.'); sys.path.insert(0, 'src/experiments/e112_single_decision')
from mtsql.common import bootstrap_paths; bootstrap_paths()
import ev as E
CH = json.load(open('src/experiments/reserve_pool/chan_eval.json', encoding='utf-8'))
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
N = len(R)
POOL = {'e055首轮池(检索:词面+首轮池)': 'e139_e055fp', '两步规划(先计划后SQL)': 'e139_plan2', '编辑式(只看上一轮SQL改写)': 'e139_edit',
        'e057首轮池(检索:向量+首轮池)': 'e138a_full_hist', 'e005(结构化程式,不展开)': 'e139_e005', 'e007(结构化+多重性,不展开)': 'e139_e007',
        '链式改写v2(自足问句+改写示例)': 'e142_chainrw_bankv2', '编辑词表(显式编辑操作)': 'e137_bi_compedit'}
NM = list(POOL); K = [POOL[n] for n in NM]
sql = lambda k, t: CH[k]['sql'].get(str(t), '') or ''
ts = lambda k, t: bool(CH[k]['ts'].get(str(t), False))
def sj(a):
    s, db = a
    e = E.executor.run(s or '', db)
    if e.status != 'ok': return a, (None, None)
    rows = tuple(sorted(map(tuple, e.rows), key=repr)); cols = tuple(c.lower() for c in e.columns)
    return a, (((rows, len(cols)) if rows else ((), cols)), cols)
jobs = sorted({(sql(k, t), R[t]['db_id']) for k in K for t in range(N)})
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
DLG = defaultdict(list)
for t, r in enumerate(R): DLG[str(r['dialog_id'])].append(t)
def stats(pool):
    q = 100 * sum(ts(pick(t, pool), t) for t in range(N)) / N
    im = 100 * sum(all(ts(pick(t, pool), t) for t in v) for v in DLG.values()) / len(DLG)
    o = 100 * sum(any(ts(k, t) for k in pool) for t in range(N)) / N
    return q, im, o
base = stats(K)
print(f'全池:QM-TS {base[0]:.2f} / IM-TS {base[1]:.2f} / pass@8 {base[2]:.2f}\n')
print(f'{"候选(信息来源/推理路径)":<32}{"单链":>7}{"去掉后ΔQM":>10}{"ΔIM":>7}{"Δpass":>7}{"独有正解":>8}{"与其余平均同错率":>14}')
for n, k in zip(NM, K):
    rest = [x for x in K if x != k]
    s = stats(rest)
    solo = sum(1 for t in range(N) if ts(k, t) and not any(ts(x, t) for x in rest))
    bw = []
    for x in rest:
        we = [t for t in range(N) if not ts(k, t) or not ts(x, t)]
        bw.append(sum(1 for t in we if not ts(k, t) and not ts(x, t) and SIG(k, t) is not None and SIG(k, t) == SIG(x, t)) / max(len(we), 1))
    single = 100 * sum(ts(k, t) for t in range(N)) / N
    print(f'{n:<34}{single:>7.2f}{s[0]-base[0]:>+10.2f}{s[1]-base[1]:>+7.2f}{s[2]-base[2]:>+7.2f}{solo:>8}{100*sum(bw)/len(bw):>13.1f}%')
