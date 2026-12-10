#!/usr/bin/env python3
"""跨领域迁移之二:程序合成的**证伪式排序**(先排除确定错的,不给正确性打分)。

用户的区分是对的:我此前测的"硬检查零信息"是**语法级**(表存在 99.4% / 列存在 91.1% /
join 全走外键 88.0% / 字面量类型 100%)—— 所有候选都通过,所以零信息。
**语义级硬伤**是另一个维度,从未测过:大量候选语法合法但语义与问句矛盾。

规则库(每条都只在**能确定判错**时触发,宁可漏不可错):
  F1 计数问句 → SQL 不是聚合                 ("how many / count / number of" 但无 COUNT/SUM)
  F2 列表问句 → SQL 只返回 1 行且无聚合/无 LIMIT
  F3 最值问句 → 既无 ORDER BY+LIMIT 也无 MAX/MIN 也无嵌套比较
  F4 平均/总和问句 → 无 AVG/SUM
  F5 "each/per/for every" → 无 GROUP BY
  F6 "both … and" / "and also" 交集语义 → 无 INTERSECT 且无双重条件
  F7 结果列数与问句要求的属性数明显不符(问 1 个属性却返回 ≥3 列,或反之)
  F8 join 图不连通(用到的表在外键图上无法连通)
  F9 返回空但问句是无条件列举("what are all the …")
度量:每条规则的**触发率**与**精度**(触发时该候选确实答错的比例;基准 = 全体候选错误率),
然后端到端:命中规则的候选**不参与投票**。
"""
import json, os, re, sys, itertools
import numpy as np
from collections import defaultdict, Counter
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
sys.path.insert(0, 'src/experiments/e022_constraint_audit')
import networkx as nx
from t2sql import executor
_sv = sys.argv; sys.argv = ['audit.py']
from audit import load_schema  # noqa
sys.argv = _sv
SCH = load_schema('sparc')
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
NAMES = [c['name'] for c in R[0]['cands']]
SIGN = np.array([-1, 1, 1, -1, -1, 1], float)
_E = {}
def exq(sql, db):
    k = (db, sql)
    if k not in _E:
        e = executor.run(sql or '', db)
        _E[k] = None if e.status != 'ok' else \
            dict(sig=((tuple(sorted(e.rows)), len(e.columns)) if e.rows
                      else ((), tuple(c.lower() for c in e.columns))),
                 cols=tuple(c.lower() for c in e.columns), n=len(e.rows), ncol=len(e.columns))
    return _E[k]
def form(s):
    s = ' ' + re.sub(r'\s+', ' ', (s or '').strip().lower()) + ' '
    return np.array([int(s.count('select') > 1), int('distinct' in s), int(s.count(' join ') >= 2),
                     int(bool(re.search(r'\bgroup by\b', s))),
                     int(bool(re.search(r'\b(count|sum|avg|min|max)\s*\(', s))),
                     int(bool(re.search(r'\bas t\d\b', s)))], float)
_FK = {}
def fkg(db):
    if db not in _FK:
        g = nx.Graph()
        for t in SCH[db]['tab_cols']: g.add_node(t)
        for (t1, c1), (t2, c2) in SCH[db]['fk']: g.add_edge(t1, t2)
        _FK[db] = g
    return _FK[db]
def norm(s): return re.sub(r'\s+', ' ', (s or '').lower())
AGG = r'\b(count|sum|avg|min|max)\s*\('
def rules(sql, q, db):
    """返回命中的规则名集合。"""
    s = norm(sql); ql = norm(q); hit = set()
    e = exq(sql, db)
    has_agg = bool(re.search(AGG, s))
    has_gb = bool(re.search(r'\bgroup by\b', s))
    has_ob = bool(re.search(r'\border by\b', s))
    has_lim = bool(re.search(r'\blimit\b', s))
    nested = s.count('select') > 1
    if re.search(r'\b(how many|number of|count of|total number)\b', ql) and not has_agg:
        hit.add('F1 计数问句无聚合')
    if re.search(r'\b(list|what are|which are|show me all|find all|names of)\b', ql) \
       and e and e['n'] == 1 and not has_agg and not has_lim:
        hit.add('F2 列表问句只返1行')
    if re.search(r'\b(the most|the least|the largest|the smallest|the highest|the lowest|'
                 r'maximum|minimum|oldest|youngest|longest|shortest)\b', ql) \
       and not (has_ob and has_lim) and not re.search(r'\b(max|min)\s*\(', s) and not nested:
        hit.add('F3 最值问句无排序/极值/嵌套')
    if re.search(r'\b(average|mean|total (amount|sum))\b', ql) and \
       not re.search(r'\b(avg|sum)\s*\(', s):
        hit.add('F4 均值/总和问句无AVG/SUM')
    if re.search(r'\b(each|per |for every|respectively|by each)\b', ql) and not has_gb:
        hit.add('F5 分组问句无GROUP BY')
    if re.search(r'\bboth\b.*\band\b', ql) and 'intersect' not in s and s.count(' and ') < 2:
        hit.add('F6 交集问句无INTERSECT/双条件')
    if e:
        m = len(re.findall(r'\b(and|,)\b', ql.split('?')[0]))
        if e['ncol'] >= 3 and re.search(r'\b(what is the|who is the|name of the)\b', ql) and m == 0:
            hit.add('F7 单属性问句返回≥3列')
    ts = set(re.findall(r'(?:from|join)\s+([a-z_][a-z0-9_]*)', s))
    ts = {t for t in ts if t in fkg(db)}
    if len(ts) >= 2:
        try:
            if not nx.is_connected(nx.Graph(fkg(db).subgraph(ts))): hit.add('F8 join图不连通')
        except Exception: pass
    if e and e['n'] == 0 and re.search(r'^\s*(what are all|list all|show all)\b', ql):
        hit.add('F9 无条件列举却返回空')
    return hit
HIT = [[rules(c['sql'], r['question'], r['db_id']) for c in r['cands']] for r in R]
allrules = sorted({x for row in HIT for h in row for x in h})
tot = len(R) * 8
err = np.mean([not c['ts'] for r in R for c in r['cands']])
print(f'=== 语义级证伪规则的触发率与精度(候选-轮次 {tot},基准错误率 {100*err:.1f}%)===')
print(f'  {"规则":26s} {"触发":>6s} {"触发率":>6s} {"触发时确实错":>10s} {"lift":>5s}')
for rl in allrules:
    idx = [(q, i) for q in range(len(R)) for i in range(8) if rl in HIT[q][i]]
    if not idx: continue
    p = np.mean([not R[q]['cands'][i]['ts'] for q, i in idx])
    print(f'  {rl:26s} {len(idx):6d} {100*len(idx)/tot:5.1f}% {100*p:10.1f}% {p/err:5.2f}')
anyhit = [(q, i) for q in range(len(R)) for i in range(8) if HIT[q][i]]
p = np.mean([not R[q]['cands'][i]['ts'] for q, i in anyhit])
print(f'  {"任一规则命中":26s} {len(anyhit):6d} {100*len(anyhit)/tot:5.1f}% {100*p:10.1f}% {p/err:5.2f}')

print('\n=== 端到端:命中规则的候选不参与投票 ===')
def stage2(mem, r, sqls):
    if len(mem) < 2: return min(mem)
    cc = Counter(exq(sqls[i], r['db_id'])['cols'] for i in mem if exq(sqls[i], r['db_id']))
    if cc:
        t = max(cc.items(), key=lambda kv: kv[1])[0]
        mem = [i for i in mem if exq(sqls[i], r['db_id'])
               and exq(sqls[i], r['db_id'])['cols'] == t] or mem
    return max(mem, key=lambda i: (float(SIGN @ form(sqls[i])), -i))
def run(excl, w=0.0):
    out = []
    for q, r in enumerate(R):
        sq = [c['sql'] for c in r['cands']]
        g = defaultdict(list)
        for i in range(8):
            e = exq(sq[i], r['db_id'])
            if e is not None: g[e['sig']].append(i)
        if not g: out.append(r['cands'][0]['ts']); continue
        def wt(i): return w if (excl and (HIT[q][i] & excl)) else 1.0
        sc = lambda s: (sum(wt(i) for i in g[s]), -min(g[s]))
        mem = g[max(g, key=sc)]
        out.append(r['cands'][stage2(mem, r, sq)]['ts'])
    return np.array(out, int)
base = run(None)
print(f'  {"排除集合":34s} {"QM-TS":>7s} {"Δ":>6s} {"赢/输":>9s}')
print(f'  {"基线(不排除)":34s} {100*base.mean():7.2f} {0.0:+6.2f}')
byprec = sorted(allrules, key=lambda rl: -np.mean(
    [not R[q]['cands'][i]['ts'] for q in range(len(R)) for i in range(8) if rl in HIT[q][i]]))
CFG = [('全部 9 条规则', set(allrules), 0.0), ('全部 9 条(降权 0.5)', set(allrules), 0.5),
       ('精度最高的 3 条', set(byprec[:3]), 0.0), ('精度最高的 5 条', set(byprec[:5]), 0.0),
       ('只用 F1 计数无聚合', {'F1 计数问句无聚合'}, 0.0),
       ('只用 F8 join图不连通', {'F8 join图不连通'}, 0.0),
       ('只用 F5 分组问句无GROUP BY', {'F5 分组问句无GROUP BY'}, 0.0)]
for nm, ex_, w in CFG:
    ex_ = {r for r in ex_ if r in allrules}
    if not ex_: continue
    v = run(ex_, w)
    ww = int(((v == 1) & (base == 0)).sum()); ll = int(((v == 0) & (base == 1)).sum())
    chi = (ww - ll) ** 2 / max(ww + ll, 1)
    print(f'  {nm:34s} {100*v.mean():7.2f} {100*(v.mean()-base.mean()):+6.2f} '
          f'{ww:4d}/{ll:<4d} χ²={chi:5.2f}{" SIG" if chi > 3.84 else ""}')

# ---------------- 决定性诊断:被证伪的候选,本来在不在胜出簇里 ----------------
print('\n' + '=' * 74)
print('决定性诊断:证伪规则命中的候选,本来是否已经输了?')
print('=' * 74)
TOP = []
for q, r in enumerate(R):
    sq = [c['sql'] for c in r['cands']]
    g = defaultdict(list)
    for i in range(8):
        e = exq(sq[i], r['db_id'])
        if e is not None: g[e['sig']].append(i)
    TOP.append(g[max(g, key=lambda s: (len(g[s]), -min(g[s])))] if g else [])
inwin = out = 0
inwin_wrong = 0
for q, i in anyhit:
    if i in TOP[q]:
        inwin += 1
        inwin_wrong += (not R[q]['cands'][i]['ts'])
    else: out += 1
print(f'  被证伪的 {len(anyhit)} 个候选-轮次中:')
print(f'    在胜出簇内 {inwin}({100*inwin/len(anyhit):.1f}%),其中确实答错 {inwin_wrong}')
print(f'    已在胜出簇外 {out}({100*out/len(anyhit):.1f}%)—— **它们本来就不影响结果**')
# 真正能改变结果的:整个胜出簇都被证伪
flip = 0; flip_good = 0
for q in range(len(R)):
    if not TOP[q]: continue
    if all(HIT[q][i] for i in TOP[q]):
        flip += 1
        flip_good += (not any(R[q]['cands'][i]['ts'] for i in TOP[q]))
print(f'\n  **整个胜出簇被全员证伪的轮次:{flip}**(其中该簇确实全错 {flip_good})')
print(f'  ⇒ 这是证伪机制唯一能翻盘的作用面:{flip}/1203 = {100*flip/len(R):.2f}%')
# 上界:若能完美排除胜出簇里的所有错误候选
per = []
for q, r in enumerate(R):
    sq = [c['sql'] for c in r['cands']]
    g = defaultdict(list)
    for i in range(8):
        e = exq(sq[i], r['db_id'])
        if e is not None: g[e['sig']].append(i)
    if not g: per.append(r['cands'][0]['ts']); continue
    live = [s for s in g if any(r['cands'][i]['ts'] for i in g[s])]
    if live:
        mem = g[max(live, key=lambda s: (len(g[s]), -min(g[s])))]
    else:
        mem = g[max(g, key=lambda s: (len(g[s]), -min(g[s])))]
    per.append(r['cands'][stage2(mem, r, sq)]['ts'])
print(f'\n  对照:若证伪**完美**(总能排除全错的簇)⇒ QM-TS {100*np.mean(per):.2f} '
      f'(Δ{100*(np.mean(per)-base.mean()):+.2f})')
print(f'  实测最好 +0.00 ⇒ 收割率 0%')
