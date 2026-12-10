#!/usr/bin/env python3
"""除了"数票",这个池子里还有哪些可用的选择判据?

选择是**轮内的候选间比较**:任何在"轮"粒度上定义的量,在同轮的候选之间是常数 = 零信息。
所以唯一有意义的度量是**轮内配对 AUC**:在同时含有正解与错解的轮里,任取一对(正,错),
该判据把正解排在前面的比例(打平记 0.5)。0.5 = 无信息。

路线先验类判据会自拟合,故按对话двух折交叉:在另一折上估先验,只在本折上评估。
"""
import json, os, re, sys
import numpy as np
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
from mtsql.planning.transition import classify_op   # 五类追问的规则判定(与检索分桶同一套)

R = [json.loads(l) for l in open(os.path.join(HERE, 'cache27.jsonl'), encoding='utf-8')]
NAMES = [c['name'] for c in R[0]['cands']]
NC = len(NAMES)
# 每条路线看到的历史表示(用于"独立佐证"判据)
HIST = {'标注行·用词类比': '自身完整输出', '骨架优先·语义类比': '自身完整输出',
        '结构蓝图·同型类比': '自身完整输出', '计划分解·状态历史': '状态块',
        '执行反馈重推': '执行结果', '不展开·仅问句': '仅问句'}
PROGRAM = {'标注行·用词类比': '标注行', '骨架优先·语义类比': '骨架优先',
           '结构蓝图·同型类比': '结构蓝图', '计划分解·状态历史': '计划分解',
           '执行反馈重推': '标注行', '不展开·仅问句': '标注行'}


def sig_of(c):
    if c['cols'] is None:
        return None
    return ('EMPTY', tuple(c['cols'])) if c['n_rows'] == 0 else \
           ('ROWS', c['rhash'], c['n_cols'])          # 执行签名(更正:此前误用 SQL 文本)


def form_bits(s):
    s = ' ' + re.sub(r'\s+', ' ', (s or '').strip().lower()) + ' '
    return dict(subq=int(s.count('select') > 1), distinct=int('distinct' in s),
                join2=int(s.count(' join ') >= 2),
                groupby=int(bool(re.search(r'\bgroup by\b', s))),
                agg=int(bool(re.search(r'\b(count|sum|avg|min|max)\s*\(', s))),
                alias=int(bool(re.search(r'\bas t\d\b', s))), length=len(s))


OPS = [classify_op(r['question']) for r in R]
DLG = [int(r['dialog_id']) for r in R]
FOLD = [d % 2 for d in DLG]                      # 按对话двух折

# ---- 先验(逐折估计,避免自拟合) ----
prior_route = {f: np.zeros(NC) for f in (0, 1)}
prior_route_op = {f: defaultdict(lambda: np.zeros(NC)) for f in (0, 1)}
cnt_route_op = {f: defaultdict(lambda: np.zeros(NC)) for f in (0, 1)}
for f in (0, 1):
    other = 1 - f
    m = [t for t in range(len(R)) if FOLD[t] == other]
    ts = np.array([[c['ts'] for c in R[t]['cands']] for t in m])
    prior_route[f] = ts.mean(0)
    for t in m:
        op = OPS[t]
        prior_route_op[f][op] += np.array([c['ts'] for c in R[t]['cands']], float)
        cnt_route_op[f][op] += 1
    for op in prior_route_op[f]:
        prior_route_op[f][op] = prior_route_op[f][op] / np.maximum(cnt_route_op[f][op], 1)


def features(t):
    """返回 dict: 判据名 -> 长度 NC 的分数向量(越大越应被选)。"""
    cands = R[t]['cands']
    sigs = [sig_of(c) for c in cands]
    cnt = Counter(s for s in sigs if s is not None)
    f = FOLD[t]
    out = {}
    # 1) 现有判据:同签名候选数(数票)
    out['① 簇大小(数票·现用)'] = np.array([cnt.get(s, 0) if s is not None else -1 for s in sigs], float)
    # 2) 路线先验
    out['② 路线全局可靠度'] = prior_route[f].copy()
    # 3) 路线 × 追问类型 条件可靠度
    out['③ 路线×追问类型可靠度'] = prior_route_op[f][OPS[t]].copy()
    # 4) 簇内"历史表示"的种数 —— 独立佐证:两票来自看到不同历史的路线,比来自同一种历史更有力
    hv = []
    for i, s in enumerate(sigs):
        if s is None:
            hv.append(-1); continue
        hv.append(len({HIST[NAMES[j]] for j, s2 in enumerate(sigs) if s2 == s}))
    out['④ 簇内历史表示种数'] = np.array(hv, float)
    # 5) 簇内"解题程式"的种数
    pv = []
    for i, s in enumerate(sigs):
        if s is None:
            pv.append(-1); continue
        pv.append(len({PROGRAM[NAMES[j]] for j, s2 in enumerate(sigs) if s2 == s}))
    out['⑤ 簇内解题程式种数'] = np.array(pv, float)
    # 6) 执行结果属性
    out['⑥ 结果非空'] = np.array([-1 if c['cols'] is None else (1 if c['n_rows'] > 0 else 0)
                              for c in cands], float)
    out['⑦ 结果行数(越少越好)'] = np.array([-1e9 if c['cols'] is None else -c['n_rows']
                                     for c in cands], float)
    out['⑧ 结果列数(越少越好)'] = np.array([-1e9 if c['cols'] is None else -c['n_cols']
                                     for c in cands], float)
    # 7) 列名多数票(现用的簇内代表规则)
    colc = Counter(tuple(c['cols']) for c in cands if c['cols'] is not None)
    out['⑨ 列名多数票'] = np.array([colc.get(tuple(c['cols']), 0) if c['cols'] is not None else -1
                              for c in cands], float)
    # 8) SQL 形式
    fb = [form_bits(c['sql']) for c in cands]
    out['⑩ 形式规则(现用平局)'] = np.array([-b['subq'] + b['distinct'] + b['join2'] - b['groupby']
                                    - b['agg'] + b['alias'] for b in fb], float)
    out['⑪ SQL 越短越好'] = np.array([-b['length'] for b in fb], float)
    return out


def inturn_auc(name_to_vecs):
    """轮内配对 AUC + 覆盖轮数。"""
    acc = defaultdict(lambda: [0.0, 0])
    for t in range(len(R)):
        ts = np.array([c['ts'] for c in R[t]['cands']])
        if ts.all() or not ts.any():
            continue                                  # 全对/全错的轮:选择无从谈起
        pos = np.where(ts)[0]; neg = np.where(~ts)[0]
        for nm, v in name_to_vecs(t).items():
            w = s = 0.0
            for a in pos:
                for b in neg:
                    s += 1
                    w += 1.0 if v[a] > v[b] else (0.5 if v[a] == v[b] else 0.0)
            acc[nm][0] += w; acc[nm][1] += s
    return {k: (100 * w / n, n) for k, (w, n) in acc.items()}


n_mixed = sum(1 for t in range(len(R))
              if 0 < sum(c['ts'] for c in R[t]['cands']) < NC)
print(f'可判别轮次(同时含正解与错解):{n_mixed} / {len(R)} = {100*n_mixed/len(R):.1f}%')
print('轮内配对 AUC(50 = 无信息):\n')
res = inturn_auc(features)
for nm, (a, n) in sorted(res.items(), key=lambda kv: -kv[1][0]):
    bar = '█' * int(round(max(a - 50, 0) / 1.2))
    print(f'  {nm:<24} {a:5.1f}   {bar}')

json.dump({k: v[0] for k, v in res.items()},
          open(os.path.join(HERE, 'signals.json'), 'w'), ensure_ascii=False, indent=1)
print('\n写出', os.path.join(HERE, 'signals.json'))
