#!/usr/bin/env python3
"""检索机制审计:现有的轮间转移检索,到底给模型看了什么?

e097 的否定路由有效,提示"检索在否定题上召不到否定示例"。若成立,这不是否定题独有的问题 ——
检索按 **classify_op 分桶 + 词元重叠排序**(`transition.py:218`),既不看问句的**结构诉求**,
也不看示例 SQL 的**结构**。本脚本逐类核查:当前问句需要某种 SQL 结构时,
top-k 召回的示例里有多少条真的含有那个结构。

结构类别(按问句线索定义诉求,按 gold SQL 定义"真的需要"):
  EXCEPT/NOT IN(否定)、INTERSECT(交集)、嵌套子查询、GROUP BY、ORDER BY+LIMIT、聚合
"""
import json, os, re, sys
import numpy as np
from collections import defaultdict, Counter
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
from mtsql.planning.transition import TransitionIndex, classify_op

R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
N = len(R)
TI = TransitionIndex('sparc')
byd = defaultdict(list)
for q, r in enumerate(R): byd[str(r['dialog_id'])].append(q)
for d in byd: byd[d].sort(key=lambda q: R[q]['turn_id'])
PREVQ = {}
for d, v in byd.items():
    for k, q in enumerate(v): PREVQ[q] = R[v[k-1]]['question'] if k else ''
STRUCT = {
    'EXCEPT/NOT IN': lambda s: 'except' in s or 'not in' in s,
    'INTERSECT': lambda s: 'intersect' in s,
    '嵌套子查询': lambda s: s.count('select') > 1,
    'GROUP BY': lambda s: bool(re.search(r'\bgroup by\b', s)),
    'ORDER BY+LIMIT': lambda s: bool(re.search(r'\border by\b', s)) and bool(re.search(r'\blimit\b', s)),
    '聚合函数': lambda s: bool(re.search(r'\b(count|sum|avg|min|max)\s*\(', s)),
}
def norm(s): return ' ' + re.sub(r'\s+', ' ', (s or '').lower()) + ' '
print('=== 检索召回的结构覆盖率(k=6,与 e055 配置一致)===')
print(f'  {"gold 需要的结构":16s} {"轮数":>5s} {"召回含该结构的示例数":>18s} {"至少1条":>8s} {"零条":>7s}')
CACHE = {}
def demos(q):
    if q not in CACHE:
        try: CACHE[q] = TI.retrieve(R[q]['question'], k=6, prev_q=PREVQ[q]) or []
        except Exception: CACHE[q] = []
    return CACHE[q]
rows = []
for nm, f in STRUCT.items():
    idx = [q for q in range(N) if f(norm(R[q]['gold']))]
    if not idx: continue
    cnt = []
    for q in idx:
        ds = demos(q)
        cnt.append(sum(1 for e in ds if f(norm(e['cur_sql']))))
    cnt = np.array(cnt)
    rows.append((nm, len(idx), cnt.mean(), (cnt >= 1).mean(), (cnt == 0).mean()))
    print(f'  {nm:16s} {len(idx):5d} {cnt.mean():18.2f} {100*(cnt>=1).mean():7.1f}% '
          f'{100*(cnt==0).mean():6.1f}%')
print(f'\n=== 对照:训练集里这些结构本来有多少 ===')
allex = [e for v in TI.buckets.values() for e in v]
print(f'  转移索引共 {len(allex)} 条')
for nm, f in STRUCT.items():
    n_ = sum(1 for e in allex if f(norm(e['cur_sql'])))
    print(f'  {nm:16s} {n_:5d} 条({100*n_/len(allex):5.1f}%)')
print(f'\n=== 按 op 桶看:每个桶里各结构的占比 ===')
print(f'  {"桶":12s} {"条数":>5s} ' + ' '.join(f'{k[:8]:>9s}' for k in STRUCT))
for op, v in TI.buckets.items():
    print(f'  {op:12s} {len(v):5d} ' + ' '.join(
        f'{100*sum(1 for e in v if f(norm(e["cur_sql"])))/max(len(v),1):8.1f}%' for f in STRUCT.values()))
print(f'\n=== 关键诊断:问句有结构线索时,检索是否倾向召回同结构示例 ===')
CUE = {'EXCEPT/NOT IN': r'\b(not|never|without|except|excluding|other than|no )\b',
       'INTERSECT': r'\bboth\b.*\band\b',
       'ORDER BY+LIMIT': r'\b(the most|the least|the largest|the smallest|the highest|the lowest|'
                         r'maximum|minimum|oldest|youngest|longest|shortest|top)\b',
       'GROUP BY': r'\b(each|per |for every|respectively|by each)\b',
       '聚合函数': r'\b(how many|number of|count of|average|total)\b'}
print(f'  {"结构":16s} {"问句有线索的轮":>12s} {"召回含该结构均值":>15s} {"随机基准":>9s} {"提升倍数":>8s}')
for nm, pat in CUE.items():
    f = STRUCT[nm]
    idx = [q for q in range(N) if re.search(pat, norm(R[q]['question']))]
    if not idx: continue
    got = np.mean([sum(1 for e in demos(q) if f(norm(e['cur_sql']))) for q in idx])
    op_base = []
    for q in idx:
        v = TI.buckets.get(classify_op(R[q]['question']), [])
        op_base.append(6 * sum(1 for e in v if f(norm(e['cur_sql']))) / max(len(v), 1))
    base = np.mean(op_base)
    print(f'  {nm:16s} {len(idx):12d} {got:15.2f} {base:9.2f} {got/max(base,1e-9):7.2f}×')

# ---------------- 桶错配诊断 ----------------
print('\n=== 桶错配:问句的结构诉求 vs 它被分到的 op 桶里有多少该结构 ===')
for nm, pat in CUE.items():
    f = STRUCT[nm]
    idx = [q for q in range(N) if re.search(pat, norm(R[q]['question']))]
    if len(idx) < 5: continue
    c = Counter(classify_op(R[q]['question']) for q in idx)
    parts = []
    for op, n_ in c.most_common():
        v = TI.buckets.get(op, [])
        frac = sum(1 for e in v if f(norm(e['cur_sql']))) / max(len(v), 1)
        parts.append(f'{op} {n_}轮/桶内{100*frac:.1f}%')
    print(f'  {nm:16s} ' + ' | '.join(parts))
print('\n=== 跨桶检索能带来多少额外素材 ===')
print(f'  {"结构":16s} {"本桶内可用":>10s} {"全库可用":>9s} {"倍数":>6s}')
for nm, f in STRUCT.items():
    tot = sum(1 for e in allex if f(norm(e['cur_sql'])))
    per_op = {op: sum(1 for e in v if f(norm(e['cur_sql']))) for op, v in TI.buckets.items()}
    idx = [q for q in range(N) if f(norm(R[q]['gold']))]
    if not idx: continue
    own = np.mean([per_op.get(classify_op(R[q]['question']), 0) for q in idx])
    print(f'  {nm:16s} {own:10.1f} {tot:9d} {tot/max(own,1e-9):5.1f}×')
