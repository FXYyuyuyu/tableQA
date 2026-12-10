#!/usr/bin/env python3
"""提案 3 的落地方式选择:SORT 弱已确认是**生成端**(池 oracle 72.36 vs 全局 81.55,
生成缺口 27.64% 是全局 18.45% 的 1.5 倍)。但"加一个专属候选"在本仓已被反复证伪
(第 34/35 节,加任何真实候选 realized ≤0),而"确定性修复施加到全部候选"是**唯一**
被验证能放大的机制(第 36 节 R1/R2:全修 +0.50,只修一个 +0.08)。

所以先解剖 SORT 的错误面,判断它是否有**确定性可修**的成分 —— 若有,应做成 R3 修复
(全候选施加)而不是第 9 个候选。

逐项比对 SORT 轮上「被选中的 SQL」与 gold 在排序四要素上的差异:
  ORDER BY 是否存在 / 排序列是否相同 / 排序方向 / LIMIT 是否存在与取值
"""
import json, os, re, sys
import numpy as np
from collections import defaultdict, Counter
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
from t2sql import executor
from mtsql.planning.transition import classify_op

R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
SIGN = np.array([-1, 1, 1, -1, -1, 1], float)
_E = {}
def ex(sql, db):
    k = (db, sql)
    if k not in _E:
        e = executor.run(sql or '', db)
        _E[k] = None if e.status != 'ok' else \
            dict(rows=tuple(sorted(e.rows)), ncol=len(e.columns),
                 cols=tuple(c.lower() for c in e.columns))
    return _E[k]
def form(s):
    s = ' ' + re.sub(r'\s+', ' ', (s or '').strip().lower()) + ' '
    return np.array([int(s.count('select') > 1), int('distinct' in s), int(s.count(' join ') >= 2),
                     int(bool(re.search(r'\bgroup by\b', s))),
                     int(bool(re.search(r'\b(count|sum|avg|min|max)\s*\(', s))),
                     int(bool(re.search(r'\bas t\d\b', s)))], float)
def pick(r):
    g = defaultdict(list)
    for i, c in enumerate(r['cands']):
        e = ex(c['sql'], r['db_id'])
        if e is None: continue
        g[(e['rows'], e['ncol']) if e['rows'] else ((), e['cols'])].append(i)
    if not g: return 0
    mem = g[max(g, key=lambda s: (len(g[s]), -min(g[s])))]
    if len(mem) < 2: return min(mem)
    cc = Counter(ex(r['cands'][i]['sql'], r['db_id'])['cols'] for i in mem)
    t = max(cc.items(), key=lambda kv: kv[1])[0]
    mem = [i for i in mem if ex(r['cands'][i]['sql'], r['db_id'])['cols'] == t] or mem
    return max(mem, key=lambda i: (float(SIGN @ form(r['cands'][i]['sql'])), -i))

def ob(sql):
    s = re.sub(r'\s+', ' ', (sql or '').lower())
    m = re.search(r'\border by\s+(.+?)(?:\s+limit\b|$)', s)
    if not m: return None
    items = [x.strip() for x in m.group(1).split(',')]
    out = []
    for it in items:
        d = 'desc' if re.search(r'\bdesc\b', it) else 'asc'
        col = re.sub(r'\b(asc|desc)\b', '', it).strip()
        col = re.sub(r'^t\d+\.', '', col)
        out.append((col, d))
    return tuple(out)
def lim(sql):
    m = re.search(r'\blimit\s+(\d+)', re.sub(r'\s+', ' ', (sql or '').lower()))
    return int(m.group(1)) if m else None

OP = np.array([classify_op(r['question']) for r in R])
idx = [q for q in range(len(R)) if OP[q] == 'SORT']
print(f'SORT 轮 {len(idx)}')
sel = {q: R[q]['cands'][pick(R[q])] for q in idx}
ok = np.array([sel[q]['ts'] for q in idx], int)
print(f'  规则正确率 {100*ok.mean():.2f}\n')
bad = [q for q in idx if not sel[q]['ts']]
print(f'=== 答错的 {len(bad)} 轮:被选中的 SQL 与 gold 在排序四要素上的差异 ===')
cat = Counter()
for q in bad:
    p, g = sel[q]['sql'], R[q]['gold']
    op_, og = ob(p), ob(g)
    lp, lg = lim(p), lim(g)
    tags = []
    if (og is None) != (op_ is None): tags.append('ORDER BY 有无不同')
    elif og and op_:
        if [c for c, _ in op_] != [c for c, _ in og]: tags.append('排序列不同')
        if [d for _, d in op_] != [d for _, d in og]: tags.append('排序方向不同')
    if (lp is None) != (lg is None): tags.append('LIMIT 有无不同')
    elif lp is not None and lp != lg: tags.append('LIMIT 取值不同')
    cat['(排序四要素完全一致,错在别处)' if not tags else ' + '.join(tags)] += 1
for k, v in cat.most_common():
    print(f'  {k:36s} {v:4d}  {100*v/len(bad):5.1f}%')
sortrelated = sum(v for k, v in cat.items() if '别处' not in k)
print(f'\n  ⇒ **{sortrelated}/{len(bad)} = {100*sortrelated/len(bad):.1f}% 的 SORT 错误确实出在排序四要素上**')

print('\n=== 这些差异有多少是"确定性可修"的?===')
def cols_of_db(db):
    from audit import load_schema  # noqa
    return None
fix_ob_missing = fix_dir = fix_lim = 0
DIRW = [(r'\b(most|largest|highest|greatest|maximum|max|top|longest|biggest|oldest|newest)\b', 'desc'),
        (r'\b(least|smallest|lowest|minimum|min|fewest|shortest|youngest)\b', 'asc')]
for q in bad:
    p, g = sel[q]['sql'], R[q]['gold']
    op_, og = ob(p), ob(g)
    ql = R[q]['question'].lower()
    if op_ and og and [c for c, _ in op_] == [c for c, _ in og] and \
       [d for _, d in op_] != [d for _, d in og]:
        want = None
        for pat, d in DIRW:
            if re.search(pat, ql): want = d; break
        if want and want == [d for _, d in og][0]: fix_dir += 1
    lp, lg = lim(p), lim(g)
    if lp is None and lg is not None and re.search(
            r'\b(the most|the least|the largest|the smallest|the highest|the lowest|top \d|'
            r'which one|what is the name of the)\b', ql):
        fix_lim += 1
    if op_ is None and og is not None and re.search(r'\b(order|sort|rank|by .* order)\b', ql):
        fix_ob_missing += 1
print(f'  方向错且问句含明确方向词、修了就对:  {fix_dir:3d} 轮')
print(f'  缺 LIMIT 且问句含"最…/哪一个"类线索:   {fix_lim:3d} 轮')
print(f'  缺 ORDER BY 且问句含排序动词:          {fix_ob_missing:3d} 轮')
tot = fix_dir + fix_lim + fix_ob_missing
print(f'  合计确定性可触及 {tot} 轮 = SORT 错误的 {100*tot/max(len(bad),1):.1f}%,'
      f'全量的 {100*tot/len(R):.2f}pp')
print(f'\n  对照:R1/R2 的作用面是 150/9624 = 1.6% 的候选-轮次,换来 +0.50pp')

print('\n=== 那 35 轮"排序四要素完全一致却仍错"的,错在哪 ===')
def proj(s):
    m = re.search(r' select (?:distinct )?(.*?) from ', ' ' + re.sub(r'\s+', ' ', (s or '').lower()) + ' ')
    return tuple(re.sub(r'^t\d+\.', '', x.strip()) for x in m.group(1).split(',') if x.strip()) if m else ()
def tabs(s):
    return frozenset(re.findall(r'(?:from|join)\s+([a-z_][a-z0-9_]*)',
                                re.sub(r'\s+', ' ', (s or '').lower())))
def wh(s):
    m = re.search(r'\bwhere\b(.*?)(?:\bgroup by\b|\border by\b|\blimit\b|$)',
                  re.sub(r'\s+', ' ', (s or '').lower()))
    return frozenset(x.strip() for x in re.split(r'\band\b', m.group(1)) if x.strip()) if m else frozenset()
cat2 = Counter()
for q in bad:
    p, g = sel[q]['sql'], R[q]['gold']
    if ob(p) != ob(g) or lim(p) != lim(g): continue
    t = []
    if proj(p) != proj(g): t.append('投影')
    if tabs(p) != tabs(g): t.append('表集合')
    if wh(p) != wh(g): t.append('过滤')
    if re.sub(r'\s+', ' ', p.lower()).count('select') != \
       re.sub(r'\s+', ' ', g.lower()).count('select'): t.append('嵌套')
    cat2['(表面全同,执行语义差异)' if not t else '+'.join(t)] += 1
for k, v in cat2.most_common():
    print(f'  {k:28s} {v:4d}  {100*v/max(sum(cat2.values()),1):5.1f}%')
print(f'\n  ⇒ SORT 轮的失败**主体不在排序**,而在投影/表集合/过滤 —— 与全局错误分布同型')
print(f'    (全局:投影 71.5% / 表集合 25.5% / n_join 32.1% / 嵌套 18.2%,第 7 节)')
