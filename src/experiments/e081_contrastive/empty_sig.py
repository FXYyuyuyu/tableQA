#!/usr/bin/env python3
"""收空后,空结果的签名粒度怎么定?

`((), n_cols)` 会把 `SELECT name FROM x WHERE <false>` 和 `SELECT age FROM y WHERE <false>`
合成同一簇 —— 两者行集都空、列数都是 1,但它们**不是同一个答案**。非空结果靠行内容自然区分,
空结果没有行内容可依,只能靠**列名**。所以收空版本应当用 `((), 列名元组)` 而不是 `((), 列数)`。

三档对比 + 官方六指标。
"""
import json, os, re, sys
import numpy as np
from collections import defaultdict, Counter
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
from t2sql import executor
from mtsql.common import bootstrap_paths, dataset_dir
bootstrap_paths()
from mtsql.data.loader import load_dialogues
from mtsql.evaluation.official import _parse_im
from util.example import Example

R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
OUT = 'src/experiments/e081_contrastive'
SIGN = np.array([-1, 1, 1, -1, -1, 1], float)
_EX = {}


def ex_of(sql, db):
    k = (db, sql)
    if k not in _EX:
        e = executor.run(sql or '', db)
        _EX[k] = None if e.status != 'ok' else \
            (tuple(sorted(e.rows)), len(e.columns), tuple(c.lower() for c in e.columns))
    return _EX[k]


def form(s):
    s = ' ' + re.sub(r'\s+', ' ', (s or '').strip().lower()) + ' '
    return np.array([int(s.count('select') > 1), int('distinct' in s), int(s.count(' join ') >= 2),
                     int(bool(re.search(r'\bgroup by\b', s))),
                     int(bool(re.search(r'\b(count|sum|avg|min|max)\s*\(', s))),
                     int(bool(re.search(r'\bas t\d\b', s)))], float)


def sig(e, mode):
    rows, ncol, cols = e
    if rows:                      return (rows, ncol)          # 非空:行内容自然区分
    if mode == 'A':               return None                  # 现部署:空被排除
    if mode == 'B':               return ((), ncol)            # 收空,按列数
    return ((), cols)                                          # 收空,按列名(B')


def pick(r, mode):
    g = defaultdict(list)
    for i in range(8):
        e = ex_of(r['cands'][i]['sql'], r['db_id'])
        if e is None: continue
        s = sig(e, mode)
        if s is None: continue
        g[s].append(i)
    if not g: return 0
    mem = g[max(g, key=lambda s: (len(g[s]), -min(g[s])))]
    if len(mem) < 2: return min(mem)
    db = r['db_id']
    C = {i: (ex_of(r['cands'][i]['sql'], db) or (None, None, None))[2] for i in mem}
    lv = [i for i in mem if C[i] is not None]
    if len(lv) >= 2:
        cc = Counter(C[i] for i in lv)
        lv = [i for i in lv if C[i] == max(cc.items(), key=lambda kv: kv[1])[0]]
    else: lv = mem
    return max(lv, key=lambda i: (float(SIGN @ form(r['cands'][i]['sql'])), -i))


GE = np.array([(lambda e: e is not None and not e[0])(ex_of(r['gold'], r['db_id'])) for r in R])
print(f'gold 在 dev 库返回空的轮 {GE.sum()} ({100*GE.mean():.2f}%)')
V = {}
for mode, nm in (('A', '现部署:排除空'), ('B', "收空 · 签名=((),列数)"), ('C', "收空 · 签名=((),列名)")):
    p = [pick(r, mode) for r in R]
    V[mode] = np.array([r['cands'][i]['ts'] for r, i in zip(R, p)], int)
    v = V[mode]
    w = int(((v == 1) & (V['A'] == 0)).sum()); l = int(((v == 0) & (V['A'] == 1)).sum())
    chi = (w - l) ** 2 / max(w + l, 1)
    tail = '' if mode == 'A' else (f'  Δ{100*(v.mean()-V["A"].mean()):+5.2f} 赢{w:3d}/输{l:3d} '
                                   f'χ²={chi:5.2f}{" SIG" if chi > 3.84 else ""}')
    print(f'  {mode} {nm:22s} QM-TS(内部) {100*v.mean():6.2f}   '
          f'gold为空的{GE.sum()}轮 {100*v[GE].mean():5.2f}   其余 {100*v[~GE].mean():5.2f}{tail}')

# 官方六指标
Example.configuration('sparc'); dev = load_dialogues('sparc', 'dev')
res = {}
for mode, nm in (('A', '现部署:排除空'), ('B', "收空 · ((),列数)"), ('C', "收空 · ((),列名)")):
    by = defaultdict(dict)
    for r in R:
        by[int(r['dialog_id'])][r['turn_id']] = r['cands'][pick(r, mode)]['sql'] or 'SELECT *'
    p = f'{OUT}/pred_empty_{mode}.sql'
    with open(p, 'w', encoding='utf-8') as f:
        for i in range(max(by) + 1):
            if i > 0: f.write('\n')
            for j in sorted(by.get(i, {})): f.write(by[i][j] + '\n')
    m = {}
    for tag, dbd in (('ts', 'database-testsuite'), ('ex', 'database')):
        Example.evaluator.change_database(os.path.join(dataset_dir('sparc'), dbd))
        qm_em, qm = Example.evaluator.accuracy(p, dev, f'{OUT}/dev_{tag}_e{mode}.txt', etype='all')
        im_em, im = _parse_im(f'{OUT}/dev_{tag}_e{mode}.txt')
        m[f'QM-{tag.upper()}'] = 100 * qm; m[f'IM-{tag.upper()}'] = 100 * im
        m['QM-EM'] = 100 * qm_em; m['IM-EM'] = 100 * im_em
    res[nm] = m
cols = ['QM-EM', 'QM-TS', 'QM-EX', 'IM-EM', 'IM-TS', 'IM-EX']
print('\n=== 官方六指标 ===')
print(f'{"配置":22s} ' + ' '.join(f'{c:>7s}' for c in cols))
for nm, m in res.items():
    print(f'{nm:22s} ' + ' '.join(f'{m[c]:7.2f}' for c in cols))
a = res['现部署:排除空']
for nm, m in res.items():
    if nm.startswith('现部署'): continue
    print(f'{"Δ vs 现部署 · " + nm.split("·")[1].strip():22s} ' +
          ' '.join(f'{m[c]-a[c]:+7.2f}' for c in cols))
