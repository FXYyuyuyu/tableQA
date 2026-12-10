#!/usr/bin/env python3
"""确定性证伪 R3:集合算子(EXCEPT/INTERSECT/UNION)左右两侧列数必须一致。

e100 诊断实测:产出的 121 条集合算子里 7 条左右列数不一致,**其中 TS 正确 0 条(0%)**。
这是零参数、零 gold 的硬约束,与 R1(连接路径)/R2(取值域)同类。
本脚本在**当前 8 候选池**上量它的覆盖面与端到端效果。
"""
import json, os, re, sys
import numpy as np
from collections import defaultdict, Counter
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
sys.path.insert(0, 'src/experiments/e022_constraint_audit')
sys.path.insert(0, 'src/experiments/e081_contrastive')
from t2sql import executor
from mtsql.common import bootstrap_paths, dataset_dir
bootstrap_paths()
from mtsql.data.loader import load_dialogues
from mtsql.evaluation.official import _parse_im
from util.example import Example
OUT = 'src/experiments/e081_contrastive'
R = [json.loads(l) for l in open(f'{OUT}/cache.jsonl', encoding='utf-8')]
N = len(R); SQ = [[c['sql'] for c in r['cands']] for r in R]
TS = np.array([[c['ts'] for c in r['cands']] for r in R], int)
SIGN = np.array([-1, 1, 1, -1, -1, 1], float)
def ncol_of(x):
    m = re.search(r'select\s+(?:distinct\s+)?(.*?)\s+from\s', x + ' ')
    if not m: return -1
    body = m.group(1)
    depth = 0; parts = 1
    for ch in body:
        if ch == '(': depth += 1
        elif ch == ')': depth -= 1
        elif ch == ',' and depth == 0: parts += 1
    return parts
def colmismatch(sql):
    t = ' ' + re.sub(r'\s+', ' ', (sql or '').lower()) + ' '
    for op in ('except', 'intersect', 'union'):
        if f' {op} ' in t:
            L, Rr = t.split(f' {op} ', 1)
            a, b = ncol_of(L), ncol_of(Rr)
            if a > 0 and b > 0 and a != b: return True
    return False
HIT = [[colmismatch(SQ[q][i]) for i in range(8)] for q in range(N)]
flat = [(q, i) for q in range(N) for i in range(8) if HIT[q][i]]
print(f'=== R3 列数一致约束在 8 候选池上的覆盖与精度 ===')
print(f'  命中 {len(flat)} 个候选-轮次({100*len(flat)/(N*8):.2f}%)')
if flat:
    print(f'  其中 TS 正确 {sum(TS[q][i] for q, i in flat)}({100*np.mean([TS[q][i] for q, i in flat]):.1f}%)'
          f',全池基准正确率 {100*TS.mean():.1f}%')
    nset = sum(1 for q in range(N) for i in range(8)
               if re.search(r'\b(except|intersect|union)\b', (SQ[q][i] or '').lower()))
    print(f'  池内含集合算子的候选-轮次 {nset},其中列数不一致占 {100*len(flat)/max(nset,1):.1f}%')
_E = {}
def exq(sql, db):
    k = (db, sql)
    if k not in _E:
        e = executor.run(sql or '', db)
        _E[k] = None if e.status != 'ok' else \
            dict(sig=((tuple(sorted(e.rows)), len(e.columns)) if e.rows
                      else ((), tuple(c.lower() for c in e.columns))),
                 cols=tuple(c.lower() for c in e.columns))
    return _E[k]
def form(s):
    s = ' ' + re.sub(r'\s+', ' ', (s or '').strip().lower()) + ' '
    return np.array([int(s.count('select') > 1), int('distinct' in s), int(s.count(' join ') >= 2),
                     int(bool(re.search(r'\bgroup by\b', s))),
                     int(bool(re.search(r'\b(count|sum|avg|min|max)\s*\(', s))),
                     int(bool(re.search(r'\bas t\d\b', s)))], float)
def stage2(mem, q):
    if len(mem) < 2: return min(mem)
    cc = Counter(exq(SQ[q][i], R[q]['db_id'])['cols'] for i in mem if exq(SQ[q][i], R[q]['db_id']))
    if cc:
        t = max(cc.items(), key=lambda kv: kv[1])[0]
        mem = [i for i in mem if exq(SQ[q][i], R[q]['db_id'])
               and exq(SQ[q][i], R[q]['db_id'])['cols'] == t] or mem
    return max(mem, key=lambda i: (float(SIGN @ form(SQ[q][i])), -i))
def run(use):
    sel = []
    for q in range(N):
        g = defaultdict(list)
        for i in range(8):
            e = exq(SQ[q][i], R[q]['db_id'])
            if e is not None: g[e['sig']].append(i)
        if not g: sel.append(0); continue
        if use and len(g) >= 2:
            surv = [s for s in g if not all(HIT[q][i] for i in g[s])]
            if surv: g = {s: g[s] for s in surv}
        sel.append(stage2(g[max(g, key=lambda s: (len(g[s]), -min(g[s])))], q))
    return np.array(sel)
b = run(False); v = run(True)
tb = np.array([TS[q][b[q]] for q in range(N)], int); tv = np.array([TS[q][v[q]] for q in range(N)], int)
w = int(((tv == 1) & (tb == 0)).sum()); l = int(((tv == 0) & (tb == 1)).sum())
print(f'\n  端到端(整簇全命中才剪):{100*tb.mean():.2f} -> {100*tv.mean():.2f} '
      f'(Δ{100*(tv.mean()-tb.mean()):+.2f}) 赢{w}/输{l}')
