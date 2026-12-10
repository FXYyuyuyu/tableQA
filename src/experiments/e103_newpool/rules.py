#!/usr/bin/env python3
"""两问:
(1) 控制簇大小后,"簇内来源多样性"还有没有信息?(独立性检验)
(2) 把它作为选择判据端到端能不能兑现成分数?

判据含义:同一个执行结果,若是由**看到不同历史 / 用不同解题程式**的路线各自独立得出,
比由几条同质路线一起得出更可信 —— 旧池无法表达这一点(8 条里 7 条同历史同程式)。
"""
import json, os, re, sys
import numpy as np
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__))
R = [json.loads(l) for l in open(os.path.join(HERE, 'cache27.jsonl'), encoding='utf-8')]
NAMES = [c['name'] for c in R[0]['cands']]
NC = len(NAMES)
DLG = np.array([int(r['dialog_id']) for r in R])
HIST = {'标注行·用词类比': 'own', '骨架优先·语义类比': 'own', '结构蓝图·同型类比': 'own',
        '计划分解·状态历史': 'state', '执行反馈重推': 'exec', '不展开·仅问句': 'nl'}
PROG = {'标注行·用词类比': 'labelled', '骨架优先·语义类比': 'skeleton',
        '结构蓝图·同型类比': 'blueprint', '计划分解·状态历史': 'plan',
        '执行反馈重推': 'labelled', '不展开·仅问句': 'labelled'}
SIGN = np.array([-1, 1, 1, -1, -1, 1], float)


def sig_of(c):
    if c['cols'] is None:
        return None
    return ('EMPTY', tuple(c['cols'])) if c['n_rows'] == 0 else \
           ('ROWS', c['rhash'], c['n_cols'])          # 执行签名(更正:此前误用 SQL 文本)


def form_v(s):
    s = ' ' + re.sub(r'\s+', ' ', (s or '').strip().lower()) + ' '
    return np.array([int(s.count('select') > 1), int('distinct' in s), int(s.count(' join ') >= 2),
                     int(bool(re.search(r'\bgroup by\b', s))),
                     int(bool(re.search(r'\b(count|sum|avg|min|max)\s*\(', s))),
                     int(bool(re.search(r'\bas t\d\b', s)))], float)


SIG = [[sig_of(c) for c in r['cands']] for r in R]
TS = np.array([[c['ts'] for c in r['cands']] for r in R])
COL = [[tuple(c['cols']) if c['cols'] is not None else None for c in r['cands']] for r in R]
FRM = [[float(SIGN @ form_v(c['sql'])) for c in r['cands']] for r in R]

# ---------- (1) 控制簇大小后的条件 AUC ----------
def cluster_stats(t):
    g = defaultdict(list)
    for i, s in enumerate(SIG[t]):
        if s is not None:
            g[s].append(i)
    return g


tot = defaultdict(lambda: [0.0, 0])
for t in range(len(R)):
    ts = TS[t]
    if ts.all() or not ts.any():
        continue
    g = cluster_stats(t)
    size = {i: len(g[SIG[t][i]]) for i in range(NC) if SIG[t][i] is not None}
    nh = {i: len({HIST[NAMES[j]] for j in g[SIG[t][i]]}) for i in size}
    npg = {i: len({PROG[NAMES[j]] for j in g[SIG[t][i]]}) for i in size}
    for a in np.where(ts)[0]:
        for b in np.where(~ts)[0]:
            if a not in size or b not in size:
                continue
            if size[a] != size[b]:                 # 只看簇大小相同的配对
                continue
            for nm, d in (('簇内历史表示种数', nh), ('簇内解题程式种数', npg)):
                w = 1.0 if d[a] > d[b] else (0.5 if d[a] == d[b] else 0.0)
                tot[nm][0] += w; tot[nm][1] += 1

print('=== (1) 控制簇大小后的条件 AUC(只比较簇大小相同的候选对)===')
for nm, (w, n) in tot.items():
    print(f'  {nm:<18} AUC {100*w/max(n,1):5.1f}   (可比配对 {n})')

# ---------- (2) 端到端:不同的簇打分规则 ----------
def select(t, score_fn):
    g = cluster_stats(t)
    if not g:
        return 0
    best = max(g, key=lambda s: score_fn(t, s, g[s]))
    mem = g[best]
    if len(mem) < 2:
        return min(mem)
    lv = [i for i in mem if COL[t][i] is not None]
    if len(lv) >= 2:
        cc = Counter(COL[t][i] for i in lv)
        top = max(cc.items(), key=lambda kv: kv[1])[0]
        lv = [i for i in lv if COL[t][i] == top] or mem
    else:
        lv = mem
    return max(lv, key=lambda i: (FRM[t][i], -i))


def n_hist(mem):
    return len({HIST[NAMES[j]] for j in mem})


def n_prog(mem):
    return len({PROG[NAMES[j]] for j in mem})


RULES = [
    ('R0 现用:簇大小', lambda t, s, m: (len(m), -min(m))),
    ('R1 历史表示种数', lambda t, s, m: (n_hist(m), -min(m))),
    ('R2 解题程式种数', lambda t, s, m: (n_prog(m), -min(m))),
    ('R3 簇大小,平局看历史种数', lambda t, s, m: (len(m), n_hist(m), -min(m))),
    ('R4 簇大小,平局看程式种数', lambda t, s, m: (len(m), n_prog(m), -min(m))),
    ('R5 历史种数,平局看簇大小', lambda t, s, m: (n_hist(m), len(m), -min(m))),
    ('R6 簇大小+0.5×历史种数', lambda t, s, m: (len(m) + 0.5 * n_hist(m), -min(m))),
    ('R7 簇大小+0.5×程式种数', lambda t, s, m: (len(m) + 0.5 * n_prog(m), -min(m))),
]

print('\n=== (2) 端到端(全量 1203 轮,其余环节与部署一致)===')
base = None
uq = sorted(set(DLG.tolist()))
rng = np.random.RandomState(0)
for nm, fn in RULES:
    ok = np.array([TS[t][select(t, fn)] for t in range(len(R))])
    byd = defaultdict(list)
    for v, d in zip(ok, DLG):
        byd[d].append(v)
    im = 100 * float(np.mean([all(v) for v in byd.values()]))
    qm = 100 * ok.mean()
    if base is None:
        base, base_ok = qm, ok
        print(f'  {nm:<24} QM-TS {qm:6.2f} | IM-TS {im:5.2f}   (基准)')
        continue
    w = int((ok & ~base_ok).sum()); l = int((~ok & base_ok).sum())
    d = ok.astype(int) - base_ok.astype(int)
    bd = defaultdict(list)
    for v, g in zip(d, DLG):
        bd[g].append(v)
    boot = []
    for _ in range(2000):
        smp = rng.choice(uq, len(uq), replace=True)
        boot.append(100 * sum(sum(bd[x]) for x in smp) / max(sum(len(bd[x]) for x in smp), 1))
    boot = np.array(boot)
    print(f'  {nm:<24} QM-TS {qm:6.2f} | IM-TS {im:5.2f} | Δ {qm-base:+5.2f} '
          f'| 赢/输 {w}/{l} | 95%CI [{np.percentile(boot,2.5):+.2f},{np.percentile(boot,97.5):+.2f}] '
          f'| P(Δ>0) {100*(boot>0).mean():.1f}%')
