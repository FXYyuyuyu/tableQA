#!/usr/bin/env python3
"""e147-B:全合一提示对照 —— 它能替代池吗?加进池有用吗?错误与池内候选相关吗?"""
import json, os, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src'); sys.path.insert(0, 'src/experiments/e112_single_decision')
from mtsql.common import bootstrap_paths; bootstrap_paths()
import ev as E
RUNS = {'e055首轮池': 'e147_e055fp', '两步规划': 'e147_plan2', '编辑式': 'e147_edit', 'e057首轮池': 'e147_e057fp',
        'e005': 'e147_e005', 'e007': 'e147_e007', '链式改写v2': 'e147_chainrw_v2', '编辑词表': 'e147_compedit', '全合一': 'e147_allin'}
TR = {}
for n, r in RUNS.items():
    d = {}
    for l in open(f'src/runs/{r}/traces.jsonl', encoding='utf-8'):
        t = json.loads(l); d[(str(t['dialog_id']), int(t['turn_id']))] = t
    TR[n] = d
NM = [n for n in RUNS if n != '全合一']
keys = sorted(set.intersection(*[set(TR[n]) for n in TR]), key=lambda k: (k[0], k[1]))
META = {k: TR[NM[0]][k] for k in keys}
sql = lambda n, k: (TR[n][k]['pred_sql'] or '').strip()
def sj(a):
    s, db = a
    e = E.executor.run(s or '', db)
    if e.status != 'ok': return a, (None, None)
    rows = tuple(sorted(map(tuple, e.rows), key=repr)); cols = tuple(c.lower() for c in e.columns)
    return a, (((rows, len(cols)) if rows else ((), cols)), cols)
jobs = {(sql(n, k), META[k]['db_id']) for n in TR for k in keys} | {(META[k]['gold'], META[k]['db_id']) for k in keys}
with ProcessPoolExecutor(max_workers=20) as ex: EXE = dict(ex.map(sj, sorted(jobs), chunksize=64))
GS = {k: EXE[(META[k]['gold'], META[k]['db_id'])][0] for k in keys}
SIG = lambda n, k: EXE[(sql(n, k), META[k]['db_id'])][0]
COL = lambda n, k: EXE[(sql(n, k), META[k]['db_id'])][1]
ok = lambda n, k: SIG(n, k) is not None and SIG(n, k) == GS[k]
def pick(k, pool):
    g = defaultdict(list)
    for n in pool:
        if SIG(n, k) is not None: g[SIG(n, k)].append(n)
    if not g: return pool[0]
    s = max(g, key=lambda s: (len(g[s]), -min(pool.index(n) for n in g[s]))); mem = g[s]
    if len(mem) < 2: return mem[0]
    lv = [n for n in mem if COL(n, k) is not None]
    if len(lv) >= 2:
        top = Counter(COL(n, k) for n in lv).most_common(1)[0][0]; lv = [n for n in lv if COL(n, k) == top]
    else: lv = mem
    return max(lv, key=lambda n: (float(E.SIGN @ E.form(sql(n, k))), -pool.index(n)))
N = len(keys)
DLG = defaultdict(list)
for k in keys: DLG[k[0]].append(k)
def stat(pool):
    pk = {k: pick(k, pool) for k in keys}
    q = 100 * sum(ok(pk[k], k) for k in keys) / N
    im = 100 * sum(all(ok(pk[k], k) for k in v) for v in DLG.values()) / len(DLG)
    o = 100 * sum(any(ok(n, k) for n in pool) for k in keys) / N
    return q, im, o
a = stat(NM); b = stat(NM + ['全合一']); c = stat([n for n in NM if n != '编辑式'] + ['全合一'])
print(f'{"配置":<26}{"QM":>8}{"IM":>8}{"pass@k":>9}')
print(f'{"8 条池":<28}{a[0]:8.2f}{a[1]:8.2f}{a[2]:9.2f}')
print(f'{"8 条池 + 全合一(9 条)":<22}{b[0]:8.2f}{b[1]:8.2f}{b[2]:9.2f}')
print(f'{"用全合一换掉编辑式":<24}{c[0]:8.2f}{c[1]:8.2f}{c[2]:9.2f}')
print(f'{"全合一单链":<26}{100*sum(ok("全合一",k) for k in keys)/N:8.2f}')
solo = sum(1 for k in keys if ok('全合一', k) and not any(ok(n, k) for n in NM))
ag = sum(sum(1 for k in keys if SIG('全合一', k) is not None and SIG('全合一', k) == SIG(n, k)) / N for n in NM) / len(NM)
bw = []
for n in NM:
    we = [k for k in keys if not ok('全合一', k) or not ok(n, k)]
    bw.append(sum(1 for k in we if not ok('全合一', k) and not ok(n, k) and SIG('全合一', k) is not None and SIG('全合一', k) == SIG(n, k)) / max(len(we), 1))
print(f'\n全合一:独有正解 {solo} 轮;与池内平均结果相同率 {100*ag:.1f}%;平均同错率 {100*sum(bw)/len(bw):.1f}%')
best = max(NM, key=lambda n: sum(ok(n, k) for k in keys))
print(f'最强单链 = {best} {100*sum(ok(best,k) for k in keys)/N:.2f};池比它高 {a[0]-100*sum(ok(best,k) for k in keys)/N:+.2f};全合一比它 {100*sum(ok("全合一",k) for k in keys)/N-100*sum(ok(best,k) for k in keys)/N:+.2f}')
