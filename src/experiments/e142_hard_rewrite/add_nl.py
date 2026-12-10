#!/usr/bin/env python3
"""Q3:NL 仅问句作为第 9 条**加入**当前最好池(不替换):QM-TS / IM-TS / pass@k / NL 独有正解。收空层。"""
import json, sys, itertools
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, 'src'); sys.path.insert(0, '.'); sys.path.insert(0, 'src/experiments/e112_single_decision')
from mtsql.common import bootstrap_paths; bootstrap_paths()
import ev as E
CH = json.load(open('src/experiments/reserve_pool/chan_eval.json', encoding='utf-8'))
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
N = len(R)
P8 = ['e139_e055fp', 'e139_plan2', 'e139_edit', 'e138a_full_hist', 'e139_e005', 'e139_e007', 'e142_chainrw_bankv2', 'e137_bi_compedit']
NL = 'e142_nl_det'
sql = lambda k, t: CH[k]['sql'].get(str(t), '') or ''
ts = lambda k, t: bool(CH[k]['ts'].get(str(t), False))
def sj(a):
    s, db = a
    e = E.executor.run(s or '', db)
    if e.status != 'ok': return a, (None, None)
    rows = tuple(sorted(map(tuple, e.rows), key=repr)); cols = tuple(c.lower() for c in e.columns)
    return a, (((rows, len(cols)) if rows else ((), cols)), cols)
jobs = sorted({(sql(k, t), R[t]['db_id']) for k in P8 + [NL] for t in range(N)})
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
    pk = {t: pick(t, pool) for t in range(N)}
    qm = 100 * sum(ts(pk[t], t) for t in range(N)) / N
    im = 100 * sum(all(ts(pk[t], t) for t in v) for v in DLG.values()) / len(DLG)
    orc = 100 * sum(any(ts(k, t) for k in pool) for t in range(N)) / N
    im_orc = 100 * sum(all(any(ts(k, t) for k in pool) for t in v) for v in DLG.values()) / len(DLG)
    return qm, im, orc, im_orc
a, b = stats(P8), stats(P8 + [NL])
print(f'{"池":<22}{"QM-TS":>8}{"IM-TS":>8}{"pass@k(轮)":>12}{"pass@k(对话)":>13}')
print(f'{"当前最好 8 条":<22}' + ''.join(f'{x:>9.2f}' for x in a))
print(f'{"+ NL(9 条,加入)":<20}' + ''.join(f'{x:>9.2f}' for x in b))
print(f'{"Δ":<24}' + ''.join(f'{y-x:>+9.2f}' for x, y in zip(a, b)))
solo = [t for t in range(N) if ts(NL, t) and not any(ts(k, t) for k in P8)]
print(f'\nNL 独有正解(8 条全错、NL 对):{len(solo)} 轮;其中首轮 {sum(R[t]["turn_id"]==0 for t in solo)},追问轮 {sum(R[t]["turn_id"]>0 for t in solo)}')
ag = sum(sum(1 for t in range(N) if SIG(NL, t) is not None and SIG(NL, t) == SIG(k, t)) / N for k in P8) / 8
print(f'NL 与池内 8 条的平均执行结果相同率 {100*ag:.1f}%')
fl = Counter()
for t in range(N):
    p0, p1 = pick(t, P8), pick(t, P8 + [NL])
    if SIG(p0, t) != SIG(p1, t): fl[('原对' if ts(p0, t) else '原错') + '→' + ('现对' if ts(p1, t) else '现错')] += 1
print('加入 NL 后胜出簇改变的轮:', dict(fl))
