#!/usr/bin/env python3
"""从 **train** 挖"问句语义 → SQL 结构"的系统性缺陷:模型在哪类语义上稳定地选错结构。

依据:e098(更对口的检索示例)端到端零转化;e097(显式结构规则)改变了 28/46 轮的 SQL。
⇒ 缺陷不在"没看到好例子",在"读题时把问句语义映射到了错误的 SQL 结构"。

方法(全部在 train 上,140 个库,不碰 dev):
  1. 对每种 SQL 结构,统计 gold 用它时问句里高频出现的词/短语(相对全体的 lift)
  2. 对每条 (问句线索 → gold 结构) 映射,测模型的**命中率**:
     gold 用了结构 Y 且问句含线索 X 时,模型产出的 SQL 有多少也用了 Y
  3. 按 (频次 × 漏检率) 排序,得到最值得写进提示词的结构规则
  4. 同时统计模型漏检时**改用了什么结构**(错误替代),这是提示词该点名纠正的
"""
import json, os, re, sys
import numpy as np
from collections import defaultdict, Counter
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
from t2sql import executor

TRUNS = ['e024_train_mining', 'e038a_train_e008a', 'e038b_train_e020',
         'e038c_train_e005', 'e031_e014_train']
rows = []
for rn in TRUNS:
    p = f'src/runs/{rn}/traces.jsonl'
    if os.path.exists(p):
        for l in open(p, encoding='utf-8'):
            if l.strip():
                t = json.loads(l)
                if t.get('pred_sql'):
                    rows.append((t['question'], t['pred_sql'], t['gold']))
print(f'train 样本 {len(rows)}(5 个 run)')
def norm(s): return ' ' + re.sub(r'\s+', ' ', (s or '').lower()) + ' '
STRUCT = {
    'EXCEPT/NOT IN': lambda s: 'except' in s or ' not in ' in s,
    'INTERSECT':     lambda s: 'intersect' in s,
    'UNION':         lambda s: ' union ' in s,
    '嵌套子查询':        lambda s: s.count('select') > 1,
    'GROUP BY':      lambda s: bool(re.search(r'\bgroup by\b', s)),
    'HAVING':        lambda s: ' having ' in s,
    'ORDER BY+LIMIT': lambda s: bool(re.search(r'\border by\b', s)) and ' limit ' in s,
    'DISTINCT':      lambda s: ' distinct ' in s,
    'COUNT':         lambda s: 'count(' in s.replace(' ', ''),
    'AVG':           lambda s: 'avg(' in s.replace(' ', ''),
    'SUM':           lambda s: 'sum(' in s.replace(' ', ''),
    'MAX/MIN':       lambda s: bool(re.search(r'\b(max|min)\s*\(', s)),
    '!=/<>':         lambda s: bool(re.search(r'(!=|<>)', s)),
    'LIKE':          lambda s: ' like ' in s,
    '多表JOIN':        lambda s: s.count(' join ') >= 1,
    'JOIN>=2':       lambda s: s.count(' join ') >= 2,
}
G = {k: np.array([f(norm(g)) for _, _, g in rows]) for k, f in STRUCT.items()}
P = {k: np.array([f(norm(p)) for _, p, _ in rows]) for k, f in STRUCT.items()}
Q = [norm(q) for q, _, _ in rows]
print('\n=== 1. 各结构的 gold 频次与模型命中率 ===')
print(f'  {"结构":16s} {"gold用它":>8s} {"占比":>6s} {"模型也用":>8s} {"命中率":>7s} {"漏检数":>6s}')
DEF = []
for k in STRUCT:
    g = G[k]; p = P[k]
    if g.sum() < 30: continue
    hitr = (g & p).sum() / max(g.sum(), 1)
    DEF.append((int(g.sum()), hitr, k))
    print(f'  {k:16s} {int(g.sum()):8d} {100*g.mean():5.1f}% {int((g&p).sum()):8d} '
          f'{100*hitr:6.1f}% {int((g&~p).sum()):6d}')
print('\n=== 2. 漏检时模型改用了什么结构(错误替代)===')
for n_, hitr, k in sorted(DEF, key=lambda x: x[1])[:6]:
    miss = G[k] & ~P[k]
    if miss.sum() < 10: continue
    alt = Counter()
    for k2 in STRUCT:
        if k2 == k: continue
        alt[k2] = int((miss & P[k2]).sum())
    top = [f'{a}({100*b/max(miss.sum(),1):.0f}%)' for a, b in alt.most_common(4) if b]
    print(f'  {k:16s} 漏检 {int(miss.sum()):4d} 次,改用了:' + ' / '.join(top))
print('\n=== 3. 问句线索挖掘:gold 用某结构时,哪些词的 lift 最高 ===')
STOP = set('the a an of to in for and or is are was were be do does did what which who whom whose '
           'how many much all with by on at from that this these those there their its it as'.split())
def toks(s): return [w for w in re.findall(r"[a-z']+", s) if w not in STOP and len(w) > 2]
ALLT = Counter()
for q in Q: ALLT.update(set(toks(q)))
TOT = len(Q)
MINED = {}
for n_, hitr, k in sorted(DEF, key=lambda x: x[1]):
    g = G[k]
    if g.sum() < 30: continue
    sub = Counter()
    for i, q in enumerate(Q):
        if g[i]: sub.update(set(toks(q)))
    cand = []
    for w, c in sub.items():
        if c < 12: continue
        lift = (c / g.sum()) / max(ALLT[w] / TOT, 1e-9)
        if lift >= 2.0: cand.append((lift, c, w))
    cand.sort(reverse=True)
    MINED[k] = cand[:10]
    if cand:
        print(f'  {k:16s} 命中率 {100*hitr:4.1f}%  高 lift 词:' +
              ' '.join(f'{w}({l:.1f}x)' for l, c, w in cand[:8]))
print('\n=== 4. 缺陷排序:按 (漏检数 × 该结构的可诊断性) ===')
print(f'  {"结构":16s} {"漏检数":>6s} {"命中率":>7s} {"有线索词":>7s} {"缺陷分":>7s}')
score = []
for n_, hitr, k in DEF:
    miss = int((G[k] & ~P[k]).sum())
    ncue = len(MINED.get(k, []))
    score.append((miss * (1 - hitr) * (1 if ncue else 0.3), miss, hitr, ncue, k))
score.sort(reverse=True)
for s_, miss, hitr, ncue, k in score[:10]:
    print(f'  {k:16s} {miss:6d} {100*hitr:6.1f}% {ncue:7d} {s_:7.1f}')
json.dump({k: [[float(l), int(c), w] for l, c, w in v] for k, v in MINED.items()},
          open('src/experiments/e081_contrastive/_struct_cues.json', 'w'), ensure_ascii=False)
print('\n  线索词已存 _struct_cues.json')
