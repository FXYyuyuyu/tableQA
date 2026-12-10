#!/usr/bin/env python3
"""用户三问之 1、2:
  Q1 已验证的正向机制还有哪些?R1/R2 修复是施加在单候选还是所有候选上?
     —— 代码事实:`build_cache.py:81` 逐候选调用 repair(),部署栈第 87 行记"逐候选",
        即**已经施加在全部 8 个候选上**。缓存保留了未修复的 `raw`,所以可以直接做范围消融。
  Q2 把已验证的正向机制施加到多个候选槽位,让它从"多一票"变成"多数票",有没有增益?
     —— 修复类机制本来就是全池施加,正好可以反过来测:**只修一个 vs 修全部**,
        差值就是"机制成为多数"相对"机制只占一票"的增量。

范围档位:
  none      八个候选都不修
  main      只修主候选 e055(机制只占一票)
  retr      只修四个检索候选
  half      修前四个
  all       八个都修(现部署)
"""
import json, os, re, sys
import numpy as np
from collections import defaultdict, Counter
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
from t2sql import executor
from t2sql.genutil import ex_correct

R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
NAMES = [c['name'] for c in R[0]['cands']]
print('候选:', NAMES)
print('缓存是否保留未修复 raw:', 'raw' in R[0]['cands'][0])
nrep = sum(1 for r in R for c in r['cands'] if c.get('repaired'))
print(f'被修复改动过的候选-轮次:{nrep} / {len(R)*8} ({100*nrep/(len(R)*8):.1f}%)\n')

SIGN = np.array([-1, 1, 1, -1, -1, 1], float)
_E = {}
def facts(sql, db):
    k = (db, sql)
    if k not in _E:
        e = executor.run(sql or '', db)
        _E[k] = None if e.status != 'ok' else \
            (((tuple(sorted(e.rows)), len(e.columns)) if e.rows else
              ((), tuple(c.lower() for c in e.columns))), tuple(c.lower() for c in e.columns))
    return _E[k]
def form(s):
    s = ' ' + re.sub(r'\s+', ' ', (s or '').strip().lower()) + ' '
    return np.array([int(s.count('select') > 1), int('distinct' in s), int(s.count(' join ') >= 2),
                     int(bool(re.search(r'\bgroup by\b', s))),
                     int(bool(re.search(r'\b(count|sum|avg|min|max)\s*\(', s))),
                     int(bool(re.search(r'\bas t\d\b', s)))], float)
_TS = {}
def ts_of(sql, db, gold):
    k = (db, sql, gold)
    if k not in _TS: _TS[k] = bool(ex_correct(sql, gold, db)) if sql else False
    return _TS[k]


def run(scope):
    """scope = 需要施加修复的候选下标集合。"""
    out = np.zeros(len(R), int); single = np.zeros(len(R), int)
    for q, r in enumerate(R):
        sqls = [(c['sql'] if i in scope else c['raw']) for i, c in enumerate(r['cands'])]
        g = defaultdict(list)
        for i, sq in enumerate(sqls):
            f = facts(sq, r['db_id'])
            if f is not None: g[f[0]].append(i)
        if not g:
            out[q] = ts_of(sqls[0], r['db_id'], r['gold']); single[q] = out[q]; continue
        mem = g[max(g, key=lambda s: (len(g[s]), -min(g[s])))]
        if len(mem) >= 2:
            cc = Counter(facts(sqls[i], r['db_id'])[1] for i in mem)
            top = max(cc.items(), key=lambda kv: kv[1])[0]
            m2 = [i for i in mem if facts(sqls[i], r['db_id'])[1] == top]
            if m2: mem = m2
            best = max(mem, key=lambda i: (float(SIGN @ form(sqls[i])), -i))
        else: best = min(mem)
        out[q] = ts_of(sqls[best], r['db_id'], r['gold'])
        single[q] = ts_of(sqls[0], r['db_id'], r['gold'])
    return out, single


print('=== 修复范围消融:机制施加到几个槽位 ===')
SC = [('none  八个都不修', set()), ('main  只修 e055(占一票)', {0}),
      ('nt    只修两个 no-think', {4, 5}), ('retr  只修四个检索', {0, 1, 2, 3}),
      ('half  修前四个', {0, 1, 2, 3}), ('six   修六个(不修 e007/NL)', {0, 1, 2, 3, 4, 6}),
      ('all   八个都修(现部署)', set(range(8)))]
res = {}
print(f'  {"范围":30s} {"池 QM-TS":>9s} {"Δ vs none":>10s} {"主候选单体TS":>12s} {"oracle":>7s}')
for nm, sc in SC:
    v, sg = run(sc)
    orc = 100 * np.mean([any(ts_of(c['sql'] if i in sc else c['raw'], r['db_id'], r['gold'])
                             for i, c in enumerate(r['cands'])) for r in R])
    res[nm] = v
    print(f'  {nm:30s} {100*v.mean():9.2f} {100*(v.mean()-res["none  八个都不修"].mean()):+10.2f} '
          f'{100*sg.mean():12.2f} {orc:7.2f}')
b_none = res['none  八个都不修']; b_all = res['all   八个都修(现部署)']
b_main = res['main  只修 e055(占一票)']
def mc(a, b):
    w = int(((a == 1) & (b == 0)).sum()); l = int(((a == 0) & (b == 1)).sum())
    return w, l, (w - l) ** 2 / max(w + l, 1)
w, l, chi = mc(b_all, b_none)
print(f'\n  全修 vs 不修:{100*(b_all.mean()-b_none.mean()):+.2f}  赢{w}/输{l} χ²={chi:.2f}'
      f'{" SIG" if chi > 3.84 else ""}')
w, l, chi = mc(b_main, b_none)
print(f'  只修主候选 vs 不修:{100*(b_main.mean()-b_none.mean()):+.2f}  赢{w}/输{l} χ²={chi:.2f}')
w, l, chi = mc(b_all, b_main)
print(f'  ★全修 vs 只修一个:{100*(b_all.mean()-b_main.mean()):+.2f}  赢{w}/输{l} χ²={chi:.2f}'
      f'{" SIG" if chi > 3.84 else ""}')
print(f'\n  ⇒ 「机制成为多数」相对「机制只占一票」的增量 = '
      f'{100*(b_all.mean()-b_main.mean()):+.2f}pp')
