#!/usr/bin/env python3
"""同源对照(用户指出的口径问题):plan 版全是 DashScope,池内 8 候选全是本地 vLLM,
跨源比较把协议效应与 ~1.5pp 的来源差混在一起。本脚本用 **同为 DashScope 的原版**(e091,
`gen_plansoft.py --noplan`,同检索配置、历史按 runner.py 的 carried=response 携带完整响应)
做对照。

(账号中途欠费停服过一次,换 key 后 `--resume` 续跑,四臂均已完成 1203 轮 0 失败。)

同时做**池级同源对照**,这是用户指出的第二处口径问题:
    P0  原 8 候选(4 本地检索 + 4 本地其他)      = 71.07 基线
    P0' 4 个 **API 原版** + 4 个本地其他          ← 与 P1 唯一差别就是有没有 plan 协议
    P1  4 个 **plan 版**  + 4 个本地其他
`P1 − P0'` 才是协议的池级效应;`P1 − P0` 混入了来源差。
"""
import json, os, sys
import numpy as np
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
sys.path.insert(0, 'src/experiments/e022_constraint_audit')
from t2sql import executor
from t2sql.genutil import ex_correct
_sv = sys.argv; sys.argv = ['repair.py']
from repair import repair_join, repair_value, full_support, train_join_support  # noqa
from audit import load_schema  # noqa
sys.argv = _sv
_SCH = load_schema('sparc'); _TSUP = train_join_support('sparc', _SCH); _FSUP = {}
def repair(sql, db):
    if db not in _FSUP: _FSUP[db] = full_support(db, _SCH[db], _TSUP)
    s1, _, _ = repair_join(sql, _SCH[db], _FSUP[db])
    if s1: sql = s1
    s2, _, _ = repair_value(sql, os.path.join('data', 'sparc', 'database', db, db + '.sqlite'))
    if s2: sql = s2
    return sql

PAIR = {'e055': ('e091_api_e055', 'e088_plansoft3'),
        'e054': ('e091_api_e054', 'e090_plansoft_e054'),
        'e056': ('e091_api_e056', 'e090_plansoft_e056'),
        'e057': ('e091_api_e057', 'e090_plansoft_e057')}
LOC = {'e055': 'e055_retr_k6', 'e054': 'e054_retrieval',
       'e056': 'e056_retr_k8', 'e057': 'e057_retr_embed'}
L = {}
for v, (api, plan) in PAIR.items():
    for tag, run in (('API原版', api), ('plan版', plan)):
        d = {}
        for l in open(f'src/runs/{run}/traces.jsonl', encoding='utf-8'):
            if l.strip():
                t = json.loads(l)
                if t.get('pred_sql'): d[(str(t['dialog_id']), t['turn_id'])] = t
        L[(v, tag)] = d

R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
KEY = [(r['dialog_id'], r['turn_id']) for r in R]
cov = [k for k in KEY if all(k in L[(v, t)] for v in PAIR for t in ('API原版', 'plan版'))]
S = set(cov)
print(f'四臂共同覆盖 {len(cov)}/1203 轮 ({100*len(cov)/1203:.0f}%);'
      f'API 原版各臂完成 ' + ' '.join(f'{v}:{len(L[(v,"API原版")])}' for v in PAIR))


def work(a):
    k, db, gold, v, tag = a
    raw = (L[(v, tag)].get(k) or {}).get('pred_sql', '') or ''
    try: sql = repair(raw, db) if raw else ''
    except Exception: sql = raw
    return (sql, bool(ex_correct(sql, gold, db)) if sql else False)


jobs = [((r['dialog_id'], r['turn_id']), r['db_id'], r['gold'], v, t)
        for v in PAIR for t in ('API原版', 'plan版')
        for r in R if (r['dialog_id'], r['turn_id']) in S]
with ProcessPoolExecutor(max_workers=20) as ex:
    res = list(ex.map(work, jobs, chunksize=16))
V = {}; REP = {}; TSV = {}; i = 0
COVK = [k for k in KEY if k in S]
for v in PAIR:
    for t in ('API原版', 'plan版'):
        blk = res[i:i+len(cov)]; i += len(cov)
        V[(v, t)] = np.array([b[1] for b in blk], int)
        REP[(v, t)] = {k: b[0] for k, b in zip(COVK, blk)}
        TSV[(v, t)] = {k: b[1] for k, b in zip(COVK, blk)}
LOCAL = {v: np.array([r['cands'][[c['name'] for c in R[0]['cands']].index(LOC[v])]['ts']
                      for r in R if (r['dialog_id'], r['turn_id']) in S], int) for v in PAIR}
D = np.array([min(r['turn_id'], 3) for r in R if (r['dialog_id'], r['turn_id']) in S])

print(f'\n=== 同源对照(仅 {len(cov)} 共同覆盖轮)===')
print(f'  {"成员":8s} {"本地原版":>8s} {"API原版":>8s} {"来源差":>7s} {"plan版":>8s} '
      f'{"★协议效应":>9s} {"赢/输":>9s}')
for v in PAIR:
    a, b, c = LOCAL[v], V[(v, 'API原版')], V[(v, 'plan版')]
    w = int(((c == 1) & (b == 0)).sum()); l = int(((c == 0) & (b == 1)).sum())
    chi = (w - l) ** 2 / max(w + l, 1)
    print(f'  {v:8s} {100*a.mean():8.2f} {100*b.mean():8.2f} {100*(b.mean()-a.mean()):+7.2f} '
          f'{100*c.mean():8.2f} {100*(c.mean()-b.mean()):+9.2f} {w:4d}/{l:<4d} '
          f'χ²={chi:.2f}{" SIG" if chi > 3.84 else ""}')
ma = np.mean([LOCAL[v].mean() for v in PAIR]); mb = np.mean([V[(v, "API原版")].mean() for v in PAIR])
mc = np.mean([V[(v, "plan版")].mean() for v in PAIR])
print(f'  {"四臂均值":8s} {100*ma:8.2f} {100*mb:8.2f} {100*(mb-ma):+7.2f} {100*mc:8.2f} '
      f'{100*(mc-mb):+9.2f}')
print(f'\n  ⇒ 实测来源差(本地 − API)= {100*(ma-mb):+.2f}pp,用户估计 ~1.5pp')

# ---------------- 池级同源对照 ----------------
print('\n=== 池级同源对照 ===')
import re as _re
sys.path.insert(0, 'src/experiments/e022_constraint_audit')
from collections import Counter
NM = [c['name'] for c in R[0]['cands']]
SIGN = np.array([-1, 1, 1, -1, -1, 1], float)
_C = {}
def colnames(sql, db):
    k = (db, sql)
    if k not in _C:
        e = executor.run(sql or '', db)
        _C[k] = None if e.status != 'ok' else tuple(c.lower() for c in e.columns)
    return _C[k]
def form(x):
    x = ' ' + _re.sub(r'\s+', ' ', (x or '').strip().lower()) + ' '
    return np.array([int(x.count('select') > 1), int('distinct' in x), int(x.count(' join ') >= 2),
                     int(bool(_re.search(r'\bgroup by\b', x))),
                     int(bool(_re.search(r'\b(count|sum|avg|min|max)\s*\(', x))),
                     int(bool(_re.search(r'\bas t\d\b', x)))], float)
def sig_of(sql, db):
    e = executor.run(sql or '', db)
    if e.status != 'ok': return None
    cols = tuple(c.lower() for c in e.columns)
    return (tuple(sorted(e.rows)), len(e.columns)) if e.rows else ((), cols)   # 收空版签名
def build(swap):
    """swap: {本地候选名 -> (v,tag)},把该槽换成对应的 API 生成结果。"""
    out = []
    for r in R:
        k = (r['dialog_id'], r['turn_id'])
        cs = []
        for c in r['cands']:
            if c['name'] in swap:
                v, tag = swap[c['name']]
                sql = REP[(v, tag)].get(k, '')
                cs.append({'sql': sql, 'ts': bool(TSV[(v, tag)].get(k, False))})
            else:
                cs.append({'sql': c['sql'], 'ts': c['ts']})
        g = defaultdict(list)
        for i, c in enumerate(cs):
            sg = sig_of(c['sql'], r['db_id'])
            if sg is not None: g[sg].append(i)
        if not g: out.append(cs[0]['ts']); continue
        mem = g[max(g, key=lambda s: (len(g[s]), -min(g[s])))]
        if len(mem) < 2:
            out.append(cs[min(mem)]['ts']); continue
        C = {i: colnames(cs[i]['sql'], r['db_id']) for i in mem}
        lv = [i for i in mem if C[i] is not None]
        if len(lv) >= 2:
            cc = Counter(C[i] for i in lv)
            lv = [i for i in lv if C[i] == max(cc.items(), key=lambda kv: kv[1])[0]]
        else: lv = mem
        out.append(cs[max(lv, key=lambda i: (float(SIGN @ form(cs[i]['sql'])), -i))]['ts'])
    return np.array(out, int)
P0 = build({})
P0b = build({LOC[v]: (v, 'API原版') for v in PAIR})
P1 = build({LOC[v]: (v, 'plan版') for v in PAIR})
def cmp(a, b, na, nb):
    w = int(((a == 1) & (b == 0)).sum()); l = int(((a == 0) & (b == 1)).sum())
    chi = (w - l) ** 2 / max(w + l, 1)
    print(f'  {na} − {nb}: {100*a.mean():.2f} − {100*b.mean():.2f} = {100*(a.mean()-b.mean()):+.2f}  '
          f'赢{w:3d}/输{l:3d} χ²={chi:5.2f}{" SIG" if chi > 3.84 else ""}')
print(f'  P0  原 8 候选(全本地)            QM-TS {100*P0.mean():6.2f}')
print(f"  P0' 4 个 API 原版 + 4 本地其他     QM-TS {100*P0b.mean():6.2f}")
print(f'  P1  4 个 plan 版 + 4 本地其他      QM-TS {100*P1.mean():6.2f}')
cmp(P1, P0b, "P1 ", "P0'")
cmp(P0b, P0, "P0'", 'P0 ')
cmp(P1, P0, 'P1 ', 'P0 ')

print(f'\n=== 协议效应按轮深(四臂合并,plan版 − API原版)===')
print(f'  {"轮深":6s} {"n":>4s} {"API原版":>8s} {"plan版":>8s} {"Δ":>7s}')
for d in range(4):
    m = D == d
    b = np.mean([V[(v, 'API原版')][m].mean() for v in PAIR])
    c = np.mean([V[(v, 'plan版')][m].mean() for v in PAIR])
    print(f'  {["turn0","turn1","turn2","turn3+"][d]:6s} {m.sum():4d} {100*b:8.2f} '
          f'{100*c:8.2f} {100*(c-b):+7.2f}')
