#!/usr/bin/env python3
"""e081 step 5: CEILING of conditional contrastive selection.

Scores every candidate with all contrastive evidence the audit found real, learns a ranker with
DIALOGUE-LEVEL 5-fold CV (no peeking: a dialogue's turns are never in both train and test), then
picks argmax per turn and reports QM-TS. Answers: can conditional discrimination beat the naive
largest-cluster rule (70.16), and how far toward oracle 81.55?
"""
import json, os, re, sys
import numpy as np
from collections import defaultdict
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.join(os.getcwd(), 'src'))
from t2sql import executor
from mtsql.planning.transition import classify_op
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import GroupKFold

R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
NAMES = [c['name'] for c in R[0]['cands']]
BLOC = {0, 1, 2, 3}
by = defaultdict(dict)
for r in R: by[r['dialog_id']][r['turn_id']] = r

_ec = {}
def rows(sql, db):
    k = (db, sql)
    if k not in _ec:
        ex = executor.run(sql or '', db)
        _ec[k] = (frozenset(ex.rows), len(ex.columns)) if ex.status == 'ok' else None
    return _ec[k]

def rel(prev, cur):
    if prev is None or cur is None: return 0
    pr, _ = prev; cr, _ = cur
    if not pr or not cr: return 1
    if pr == cr: return 2
    if cr < pr: return 3
    if pr < cr: return 4
    return 5 if not (pr & cr) else 6

OPS = ['SCRATCH', 'AGGREGATE', 'REFINE', 'SORT', 'SET', 'OTHER']
def sqlf(s):
    s = ' ' + re.sub(r'\s+', ' ', (s or '').strip().lower()) + ' '
    m = re.search(r' select (.*?) from ', s)
    proj = m.group(1) if m else ''
    return [s.count(' join '), len(proj.split(',')), int('distinct' in s),
            int(bool(re.search(r'\bgroup by\b', s))), int(bool(re.search(r'\border by\b', s))),
            int(bool(re.search(r'\blimit\b', s))), int(s.count('select') > 1),
            int(bool(re.search(r'\bwhere\b', s))), len(s)]

X, Y, G, KEY = [], [], [], []
for d, turns in by.items():
    for ti in sorted(turns):
        r = turns[ti]; db = r['db_id']
        p = turns.get(ti - 1)
        prev = rows(p['cands'][p['pick']]['sql'], db) if p else None
        op = classify_op(r['question']); opv = [int(op == o) for o in OPS]
        g = defaultdict(list)
        for i, c in enumerate(r['cands']):
            if c['sig'] is not None: g[c['sig']].append(i)
        szs = sorted((len(v) for v in g.values()), reverse=True)
        big = max(g, key=lambda s: (len(g[s]), -min(g[s]))) if g else None
        for i, c in enumerate(r['cands']):
            mates = g.get(c['sig'], []) if c['sig'] is not None else []
            div_mates = len([j for j in mates if j not in BLOC])
            bloc_mates = len([j for j in mates if j in BLOC])
            f = ([int(i == k) for k in range(8)]                      # identity / strength prior
                 + [len(mates), div_mates, bloc_mates,                # cluster composition
                    int(c['sig'] == big), len(g), szs[0] if szs else 0,
                    (szs[0] - szs[1]) if len(szs) > 1 else (szs[0] if szs else 0),
                    len(mates) - (szs[0] if szs else 0),               # margin vs largest
                    int(i in BLOC), c['n_rows'], c['n_cols'],
                    int(c['status'] != 'ok'), int(c['n_rows'] == 0), int(c['repaired']),
                    ti, len(turns)]
                 + [int(rel(prev, rows(c['sql'], db)) == v) for v in range(7)]  # inter-turn relation
                 + opv + sqlf(c['sql']))
            X.append(f); Y.append(int(c['ts'])); G.append(d); KEY.append((d, ti, i))
X = np.array(X, float); Y = np.array(Y); G = np.array(G)
print(f'样本 {len(X)} (= {len(R)} 轮 x 8 候选), 特征 {X.shape[1]} 维, 正例率 {100*Y.mean():.1f}%')

score = np.zeros(len(X))
for tr, te in GroupKFold(n_splits=5).split(X, Y, groups=G):
    m = GradientBoostingClassifier(n_estimators=250, max_depth=3, learning_rate=0.06,
                                   subsample=0.9, random_state=0).fit(X[tr], Y[tr])
    score[te] = m.predict_proba(X[te])[:, 1]

byturn = defaultdict(list)
for idx, (d, ti, i) in enumerate(KEY): byturn[(d, ti)].append((score[idx], i, idx))
ok = base = orc = 0
for k, v in byturn.items():
    d, ti = k; r = by[d][ti]
    best = max(v)[1]
    ok += r['cands'][best]['ts']; base += r['pick_ok']; orc += r['oracle_ok']
n = len(byturn)
print(f'\n=== 逐对话 5 折交叉验证(无窥视) ===')
print(f'  朴素最大簇规则(现部署)     QM-TS {100*base/n:.2f}')
print(f'  学习式对比选择器           QM-TS {100*ok/n:.2f}   (Δ {100*(ok-base)/n:+.2f})')
print(f'  oracle 上界               QM-TS {100*orc/n:.2f}')
print(f'  收割率 {100*(ok-base)/max(orc-base,1):.1f}% of 可选择头部空间')

m = GradientBoostingClassifier(n_estimators=250, max_depth=3, learning_rate=0.06,
                              subsample=0.9, random_state=0).fit(X, Y)
fn = ([f'is_{x}' for x in NAMES]
      + ['簇规模', '簇内多样候选数', '簇内检索候选数', '是最大簇', '簇数', '最大簇规模',
         '最大-次大', '本簇-最大簇', '属检索簇', '返回行数', '列数', '执行失败', '空结果',
         '被修复', 'turn_id', '对话长度']
      + [f'跨轮关系_{v}' for v in range(7)] + [f'op_{o}' for o in OPS]
      + ['n_join', 'proj项数', 'distinct', 'group', 'order', 'limit', 'nested', 'where', 'sql长度'])
imp = sorted(zip(m.feature_importances_, fn), reverse=True)[:14]
print('\n  特征重要性 top14:')
for v, nm in imp: print(f'    {nm:22s} {v:.4f}')
