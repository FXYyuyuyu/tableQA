#!/usr/bin/env python3
"""e129 诊断二:现役池五个检索槽去 think 历史后,丢掉的轮里发生了什么。"""
import json, sys, itertools
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, 'src'); sys.path.insert(0, '.'); sys.path.insert(0, 'src/experiments/e112_single_decision')
from mtsql.common import bootstrap_paths; bootstrap_paths()
import ev as E
CH = json.load(open('src/experiments/reserve_pool/chan_eval.json', encoding='utf-8'))
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
N = len(R)
A = ['e115c_e055_local', 'e115g_e054_local', 'e115h_e056_local', 'e115i_e057_local', 'e121b_e020_local']
B = ['e129e_e055_nothinkhist', 'e129f_e054_nothinkhist', 'e129g_e056_nothinkhist', 'e129h_e057_nothinkhist', 'e129i_e020_nothinkhist']
REST = ['e121c_e005_local', 'e121d_e007_local', 'e121e_nl_local']
PA, PB = A[:4] + REST[:2] + [A[4]] + REST[2:], B[:4] + REST[:2] + [B[4]] + REST[2:]
KEYS = sorted(set(A + B + REST))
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
    if not g: return pool[0], 0
    s = max(g, key=lambda s: (len(g[s]), -min(pool.index(k) for k in g[s]))); mem = g[s]
    if len(mem) < 2: return mem[0], len(mem)
    lv = [k for k in mem if COL(k, t) is not None]
    if len(lv) >= 2:
        top = Counter(COL(k, t) for k in lv).most_common(1)[0][0]; lv = [k for k in lv if COL(k, t) == top]
    else: lv = mem
    return max(lv, key=lambda k: (float(E.SIGN @ E.form(sql(k, t))), -pool.index(k))), len(mem)
agr = lambda P: 100 * sum(sum(1 for t in range(N) if SIG(a, t) is not None and SIG(a, t) == SIG(b, t)) / N for a, b in itertools.combinations(P, 2)) / len(list(itertools.combinations(P, 2)))
print(f'五个检索槽彼此的执行结果相同率:原版 {agr(A):.1f}%  去think历史 {agr(B):.1f}%')
print(f'五槽都答对的轮:原版 {sum(1 for t in range(N) if all(ts(k,t) for k in A))}  去think {sum(1 for t in range(N) if all(ts(k,t) for k in B))}')
print(f'五槽都答错的轮:原版 {sum(1 for t in range(N) if not any(ts(k,t) for k in A))}  去think {sum(1 for t in range(N) if not any(ts(k,t) for k in B))}')
lost = won = 0; det = Counter()
for t in range(N):
    ka, na = pick(t, PA); kb, nb = pick(t, PB)
    oa, ob = ts(ka, t), ts(kb, t)
    if oa and not ob:
        lost += 1
        corr_b = sum(1 for k in PB if ts(k, t))
        det['丢:池里仍有正解' if corr_b else '丢:池里已无正解'] += 1
        det[f'丢·胜出簇票数 {na}→{nb}'] += 1
    elif ob and not oa: won += 1
print(f'\n池级(收空层)赢 {won} / 丢 {lost}')
for k, v in sorted(det.items()):
    if k.startswith('丢:'): print(f'  {k}: {v}')
tot = sum(v for k, v in det.items() if k.startswith('丢·'))
print('  丢掉的轮里,胜出簇票数变化(前 8):')
for k, v in Counter({k: v for k, v in det.items() if k.startswith('丢·')}).most_common(8): print(f'    {k[2:]}: {v}')
print(f'\n五槽单链正确轮的重合:原版 5 槽正确轮并集 {sum(1 for t in range(N) if any(ts(k,t) for k in A))},'
      f' 去think {sum(1 for t in range(N) if any(ts(k,t) for k in B))}')
both = sum(1 for t in range(N) if any(ts(k,t) for k in A) and any(ts(k,t) for k in B))
print(f'  两者并集的交 {both};原版独有 {sum(1 for t in range(N) if any(ts(k,t) for k in A))-both},去think 独有 {sum(1 for t in range(N) if any(ts(k,t) for k in B))-both}')
