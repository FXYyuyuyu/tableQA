#!/usr/bin/env python3
"""用户三问之 3:单模型多轮当前机制,哪个环节还可以优化?

把各环节的**已测天花板**在**统一部署口径**(收空签名 + 列名多数票 + 形式规则)下重算,
使它们直接可比。此前若干天花板是在旧口径(排除空结果)下算的。
"""
import json, os, re, sys
import numpy as np
from collections import defaultdict, Counter
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
from t2sql import executor

R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
SIGN = np.array([-1, 1, 1, -1, -1, 1], float)
_E = {}
def facts(sql, db):
    k = (db, sql)
    if k not in _E:
        e = executor.run(sql or '', db)
        _E[k] = None if e.status != 'ok' else \
            (((tuple(sorted(e.rows)), len(e.columns)) if e.rows
              else ((), tuple(c.lower() for c in e.columns))), tuple(c.lower() for c in e.columns))
    return _E[k]
def form(s):
    s = ' ' + re.sub(r'\s+', ' ', (s or '').strip().lower()) + ' '
    return np.array([int(s.count('select') > 1), int('distinct' in s), int(s.count(' join ') >= 2),
                     int(bool(re.search(r'\bgroup by\b', s))),
                     int(bool(re.search(r'\b(count|sum|avg|min|max)\s*\(', s))),
                     int(bool(re.search(r'\bas t\d\b', s)))], float)
def groups(r):
    g = defaultdict(list)
    for i, c in enumerate(r['cands']):
        f = facts(c['sql'], r['db_id'])
        if f is not None: g[f[0]].append(i)
    return g
def stage2(mem, r):
    if len(mem) < 2: return min(mem)
    cc = Counter(facts(r['cands'][i]['sql'], r['db_id'])[1] for i in mem)
    top = max(cc.items(), key=lambda kv: kv[1])[0]
    lv = [i for i in mem if facts(r['cands'][i]['sql'], r['db_id'])[1] == top] or mem
    return max(lv, key=lambda i: (float(SIGN @ form(r['cands'][i]['sql'])), -i))

cur, s1o, s2o, both, orc = [], [], [], [], []
for r in R:
    g = groups(r)
    if not g:
        v = r['cands'][0]['ts']; cur.append(v); s1o.append(v); s2o.append(v); both.append(v)
        orc.append(any(c['ts'] for c in r['cands'])); continue
    top = g[max(g, key=lambda s: (len(g[s]), -min(g[s])))]
    cur.append(r['cands'][stage2(top, r)]['ts'])
    good = [m for m in g.values() if any(r['cands'][i]['ts'] for i in m)]
    # 第一阶段 oracle:总选中含正确候选的簇,簇内仍用现规则
    s1o.append(r['cands'][stage2(max(good, key=len), r)]['ts'] if good else False)
    # 第二阶段 oracle:簇仍按现规则选,簇内完美
    s2o.append(any(r['cands'][i]['ts'] for i in top))
    both.append(bool(good))
    orc.append(any(c['ts'] for c in r['cands']))
cur, s1o, s2o, both, orc = map(lambda x: np.array(x, int), (cur, s1o, s2o, both, orc))
print('=== 各环节天花板(统一部署口径:收空签名 + 列名多数票 + 形式规则)===')
print(f'  {"环节":34s} {"QM-TS":>7s} {"相对现状":>8s}')
print(f'  {"现状(部署最优)":34s} {100*cur.mean():7.2f} {0.0:+8.2f}')
print(f'  {"簇内完美(簇仍按现规则选)":34s} {100*s2o.mean():7.2f} '
      f'{100*(s2o.mean()-cur.mean()):+8.2f}')
print(f'  {"★簇间完美(簇内仍用现规则)":34s} {100*s1o.mean():7.2f} '
      f'{100*(s1o.mean()-cur.mean()):+8.2f}')
print(f'  {"两阶段都完美 = 池 oracle":34s} {100*orc.mean():7.2f} '
      f'{100*(orc.mean()-cur.mean()):+8.2f}')
print(f'\n  ⇒ 簇间 {100*(s1o.mean()-cur.mean()):+.2f} vs 簇内 {100*(s2o.mean()-cur.mean()):+.2f} '
      f'⇒ **簇间是簇内的 {(s1o.mean()-cur.mean())/max(s2o.mean()-cur.mean(),1e-9):.1f} 倍**')
print(f'  池中根本没有正确答案的轮:{int((1-orc).sum())}({100*(1-orc).mean():.1f}%)= 生成端的墙')

print('\n=== 汇总:哪个环节还有空间(全部为本仓实测)===')
rows = [
    ('候选生成 · 加一个**完美**候选(gold 探针)', '+1.75', '第 24 节;实测加任何真实候选 ≤0'),
    ('候选生成 · 加真实新候选(CoE/binding/state…)', '−0.17 ~ −1.33', '第 34/35 节;oracle 可 +2.91 但收不上来'),
    ('确定性修复 R1/R2 · 已全池施加', '+0.50(已在基线内)', '第 36 节;4 槽位即饱和,约束面 12.5% 已挖尽'),
    ('确定性修复 · 做成众数的增量', '+0.42', '本节;只修一个仅 +0.08'),
    ('簇内选择(列名多数票+形式)', '+0.91(已在基线内)', '第 9-10 节;完美簇内还剩下表第 2 行'),
    ('★簇间选择', f'{100*(s1o.mean()-cur.mean()):+.2f}', '本节;40 种机制全败,信号中位数为 0'),
    ('成本 · 三种子分歧门控', '−0.08,省 37.5% 算力', '第 34.7 节;唯一可部署的新收获'),
    ('多轮 · 只错一轮的对话', 'IM +28.20', '第 34.8 节;需修 119 轮 = 错误轮的 34.6%'),
    ('多轮 · 级联', '−30.55pp 代价', '第 34.8 节;turn1 −26.3 → turn3 −38.1'),
]
print(f'  {"环节":42s} {"空间":>18s}  依据')
for a, b_, c in rows:
    print(f'  {a:42s} {b_:>18s}  {c}')
