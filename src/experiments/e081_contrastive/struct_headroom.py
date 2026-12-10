#!/usr/bin/env python3
"""在**部署基线(配置 F)**上审视各 SQL 结构还剩多少空间。

方法学约束(本轮教训):不再对照任何单通道。基线一律取配置 F 已提交的 SQL(pred_F.sql)。
逐结构报:
  gold 用它的轮数 / F 的命中率 / 过度应用率 / 这些轮上 F 的 TS
  **池 oracle 命中率**:8 候选里有没有人写对了这个结构(= 选择端可及的空间)
  **池 oracle TS**:这些轮上池里有没有正确答案(= 生成端的墙)
"""
import json, os, re, sys
import numpy as np
from collections import defaultdict, Counter
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
sys.path.insert(0, 'src/experiments/e022_constraint_audit')
from t2sql import executor
from t2sql.genutil import ex_correct
_sv = sys.argv; sys.argv = ['repair.py']
from repair import repair_join, repair_value, full_support, train_join_support  # noqa
from audit import load_schema  # noqa
sys.argv = _sv
SCH = load_schema('sparc'); TSUP = train_join_support('sparc', SCH); FS = {}
def rep(sql, db):
    if db not in FS: FS[db] = full_support(db, SCH[db], TSUP)
    s1, _, _ = repair_join(sql, SCH[db], FS[db])
    if s1: sql = s1
    s2, _, _ = repair_value(sql, os.path.join('data', 'sparc', 'database', db, db + '.sqlite'))
    return s2 or sql
OUT = 'src/experiments/e081_contrastive'
R = [json.loads(l) for l in open(f'{OUT}/cache.jsonl', encoding='utf-8')]
N = len(R)
SQ = [[c['sql'] for c in r['cands']] for r in R]
TS = np.array([[c['ts'] for c in r['cands']] for r in R], int)
F = [l.strip() for l in open(f'{OUT}/pred_F.sql', encoding='utf-8') if l.strip()]
assert len(F) == N
def w(a):
    s, g, db = a
    try: s2 = rep(s, db) if s else ''
    except Exception: s2 = s
    return bool(ex_correct(s2, g, db)) if s2 else False
with ProcessPoolExecutor(max_workers=20) as ex:
    TF = np.array(list(ex.map(w, [(F[q], R[q]['gold'], R[q]['db_id']) for q in range(N)],
                              chunksize=16)), int)
print(f'配置 F 全量 QM-TS {100*TF.mean():.2f};池 oracle {100*np.mean(TS.max(1)):.2f}')
def norm(s): return ' ' + re.sub(r'\s+', ' ', (s or '').lower()) + ' '
ST = {
    'EXCEPT/NOT IN':  lambda s: 'except' in s or ' not in ' in s,
    'INTERSECT':      lambda s: 'intersect' in s,
    'UNION':          lambda s: ' union ' in s,
    '嵌套子查询':         lambda s: s.count('select') > 1,
    'GROUP BY':       lambda s: bool(re.search(r'\bgroup by\b', s)),
    'HAVING':         lambda s: ' having ' in s,
    'ORDER BY':       lambda s: bool(re.search(r'\border by\b', s)),
    'ORDER BY+LIMIT': lambda s: bool(re.search(r'\border by\b', s)) and ' limit ' in s,
    'LIMIT':          lambda s: ' limit ' in s,
    'DISTINCT':       lambda s: ' distinct ' in s,
    'COUNT':          lambda s: 'count(' in s.replace(' ', ''),
    'AVG':            lambda s: 'avg(' in s.replace(' ', ''),
    'SUM':            lambda s: 'sum(' in s.replace(' ', ''),
    'MAX/MIN':        lambda s: bool(re.search(r'\b(max|min)\s*\(', s)),
    '!=/<>':          lambda s: bool(re.search(r'(!=|<>)', s)),
    'LIKE':           lambda s: ' like ' in s,
    'JOIN':           lambda s: ' join ' in s,
    'JOIN>=2':        lambda s: s.count(' join ') >= 2,
    'SELECT *':       lambda s: bool(re.search(r'select\s+\*', s)),
}
print('\n=== 逐结构:配置 F 的命中率 / 池 oracle 命中率 / 这些轮的 TS ===')
print(f'  {"结构":16s} {"gold轮数":>7s} {"F命中":>6s} {"池能命中":>7s} {"可及空间":>7s} '
      f'{"F的TS":>6s} {"池oracle TS":>10s} {"过度应用":>7s}')
rows = []
for nm, f in ST.items():
    idx = [q for q in range(N) if f(norm(R[q]['gold']))]
    if len(idx) < 8: continue
    hf = np.mean([f(norm(F[q])) for q in idx])
    hp = np.mean([any(f(norm(SQ[q][i])) for i in range(8)) for q in idx])
    tsf = np.mean([TF[q] for q in idx]); tso = np.mean([TS[q].max() for q in idx])
    neg = [q for q in range(N) if not f(norm(R[q]['gold']))]
    over = np.mean([f(norm(F[q])) for q in neg])
    rows.append((nm, len(idx), hf, hp, hp - hf, tsf, tso, over))
    print(f'  {nm:16s} {len(idx):7d} {100*hf:5.1f}% {100*hp:6.1f}% {100*(hp-hf):+6.1f} '
          f'{100*tsf:5.1f}% {100*tso:9.1f}% {100*over:6.2f}%')
print('\n=== 按"可及空间 × 轮数"排序:选择端还能捞多少 ===')
print(f'  {"结构":16s} {"轮数":>5s} {"可及空间":>7s} {"折合全量":>8s} {"F的TS":>6s} {"池oracle":>8s} {"TS缺口":>7s}')
for nm, n_, hf, hp, gap, tsf, tso, over in sorted(rows, key=lambda x: -x[4]*x[1]):
    print(f'  {nm:16s} {n_:5d} {100*gap:+6.1f}% {100*gap*n_/N:+7.2f}pp '
          f'{100*tsf:5.1f}% {100*tso:7.1f}% {100*(tso-tsf):+6.1f}')
print('\n=== 生成端的墙:这些轮上池里根本没有正确答案的比例 ===')
print(f'  {"结构":16s} {"轮数":>5s} {"池无正确":>8s} {"折合全量":>8s}')
for nm, n_, hf, hp, gap, tsf, tso, over in sorted(rows, key=lambda x: x[6]):
    print(f'  {nm:16s} {n_:5d} {100*(1-tso):7.1f}% {100*(1-tso)*n_/N:+7.2f}pp')
