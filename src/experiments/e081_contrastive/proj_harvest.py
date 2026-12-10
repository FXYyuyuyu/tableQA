#!/usr/bin/env python3
"""e081 step 15: harvest the ONE directional regularity in the gap.

The anatomy found exactly two significant directions, both the same thing: the picked-WRONG
candidate OVER-ENUMERATES the projection where the correct one uses SELECT * (proj-cols chi2=9.0,
SELECT * chi2=11.9; vs gold 38 vs 8). The earlier 46-feature ceiling test did NOT contain a
SELECT-* feature nor any question-form cue, so it did not test this.

Two contenders:
  P1  deterministic conditional rule : whole-entity question with no named attribute -> prefer the
      cluster whose SQL is SELECT *; refine question -> inherit the previous turn's projection style.
      NO fitted parameters.
  P2  learned, with the projection/question-form features ADDED to the earlier 46, dialogue-level CV.
"""
import json, re, sys, os
import numpy as np
from collections import defaultdict
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
from mtsql.planning.transition import classify_op
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import GroupKFold

R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
NAMES = [c['name'] for c in R[0]['cands']]; POOL = list(range(8)); N = len(R)
BLOC = {0, 1, 2, 3}
by = defaultdict(dict)
for r in R: by[r['dialog_id']][r['turn_id']] = r

_ATTR = ['name', 'names', 'code', 'codes', 'abbreviation', 'abbreviations', 'id', 'ids', 'title',
         'titles', 'city', 'cities', 'country', 'countries', 'age', 'ages', 'population',
         'capacity', 'year', 'years', 'date', 'dates', 'address', 'phone']
_WHOLE = re.compile(r'^\s*(what|which|who|show|list|give)\s+(is|are|me)?\s*(all\s+)?(the\s+)?', re.I)
_REFINE = re.compile(r'\b(of|among|from)\s+(these|those|them)\b|\bof this\b', re.I)
_COUNT = re.compile(r'\bhow many\b|\bnumber of\b|\bcount of\b|\btotal number\b', re.I)


def proj_of(s):
    m = re.search(r' select (.*?) from ', ' ' + re.sub(r'\s+', ' ', (s or '').strip().lower()) + ' ')
    return m.group(1) if m else ''


def has_star(s): return '*' in proj_of(s)
def ncol(s):
    p = proj_of(s); return len(p.split(',')) if p else 0


def clusters(r):
    g = defaultdict(list)
    for i in POOL:
        if r['cands'][i]['sig'] is not None: g[r['cands'][i]['sig']].append(i)
    return g


def naive(r):
    g = clusters(r)
    return min(g[max(g, key=lambda s: (len(g[s]), -min(g[s])))]) if g else 0


# ---------------- P1: deterministic conditional rule ----------------
def p1(r, prev_pick_sql):
    g = clusters(r)
    if not g: return 0
    q = ' ' + (r['question'] or '').lower().strip() + ' '
    want = None
    if _COUNT.search(q):
        want = None
    elif _REFINE.search(q) and prev_pick_sql:
        want = has_star(prev_pick_sql)                       # inherit previous projection style
    elif _WHOLE.search(q) and not any(re.search(r'\b' + a + r'\b', q) for a in _ATTR):
        want = True                                          # whole-entity, no named attribute -> *
    if want is None:
        return naive(r)
    cand_groups = [(len(v), -min(v), s) for s, v in g.items()
                   if has_star(r['cands'][min(v)]['sql']) == want]
    if not cand_groups:
        return naive(r)
    best = max(cand_groups)[2]
    return min(g[best])


ok0 = ok1 = 0; w1 = l1 = 0
for r in R:
    p = by[r['dialog_id']].get(r['turn_id'] - 1)
    prev_sql = p['cands'][naive(p)]['sql'] if p else ''
    a = r['cands'][naive(r)]['ts']; b = r['cands'][p1(r, prev_sql)]['ts']
    ok0 += a; ok1 += b; w1 += (b and not a); l1 += (a and not b)
chi = (w1 - l1) ** 2 / max(w1 + l1, 1)
print(f'=== P1 确定性条件规则(无拟合参数)===')
print(f'  朴素规则   QM-TS {100*ok0/N:.2f}')
print(f'  P1 投影约定 QM-TS {100*ok1/N:.2f}   (Δ {100*(ok1-ok0)/N:+.2f})')
print(f'  赢 {w1} / 输 {l1}   McNemar χ²={chi:.2f} ({"SIG p<0.05" if chi > 3.84 else "不显著"})')

# ---------------- P2: learned, WITH projection features ----------------
OPS = ['SCRATCH', 'AGGREGATE', 'REFINE', 'SORT', 'SET', 'OTHER']
X, Y, G, K = [], [], [], []
for r in R:
    g = clusters(r); szs = sorted((len(v) for v in g.values()), reverse=True)
    big = max(g, key=lambda s: (len(g[s]), -min(g[s]))) if g else None
    q = ' ' + (r['question'] or '').lower().strip() + ' '
    qf = [int(bool(_WHOLE.search(q))), int(bool(_REFINE.search(q))), int(bool(_COUNT.search(q))),
          int(any(re.search(r'\b' + a + r'\b', q) for a in _ATTR))]
    op = classify_op(r['question']); opv = [int(op == o) for o in OPS]
    p = by[r['dialog_id']].get(r['turn_id'] - 1)
    prev_star = int(has_star(p['cands'][naive(p)]['sql'])) if p else -1
    for i in POOL:
        c = r['cands'][i]; mates = g.get(c['sig'], []) if c['sig'] is not None else []
        st = int(has_star(c['sql']))
        f = ([int(i == k) for k in range(8)]
             + [len(mates), len([j for j in mates if j not in BLOC]), int(c['sig'] == big),
                len(g), szs[0] if szs else 0, (szs[0]-szs[1]) if len(szs) > 1 else 0,
                c['n_rows'], c['n_cols'], int(c['status'] != 'ok'), int(c['n_rows'] == 0),
                r['turn_id']]
             # --- NEW: projection & question-form evidence ---
             + [st, ncol(c['sql']), prev_star, int(st == prev_star),
                int(qf[0] and not qf[3] and st), int(qf[3] and not st), st * qf[1]]
             + qf + opv)
        X.append(f); Y.append(int(c['ts'])); G.append(r['dialog_id']); K.append((r['dialog_id'], r['turn_id'], i))
X = np.array(X, float); Y = np.array(Y); G = np.array(G)
sc = np.zeros(len(X))
for tr, te in GroupKFold(n_splits=5).split(X, Y, groups=G):
    m = GradientBoostingClassifier(n_estimators=250, max_depth=3, learning_rate=0.06,
                                   subsample=0.9, random_state=0).fit(X[tr], Y[tr])
    sc[te] = m.predict_proba(X[te])[:, 1]
S = {k: v for k, v in zip(K, sc)}
ok2 = w2 = l2 = 0
for r in R:
    a = r['cands'][naive(r)]['ts']
    b_i = max(POOL, key=lambda i: (S[(r['dialog_id'], r['turn_id'], i)], -i))
    b = r['cands'][b_i]['ts']
    ok2 += b; w2 += (b and not a); l2 += (a and not b)
chi2 = (w2 - l2) ** 2 / max(w2 + l2, 1)
print(f'\n=== P2 学习式 + 投影/问句形态特征(逐对话 5 折 CV)===')
print(f'  QM-TS {100*ok2/N:.2f}   (Δ {100*(ok2-ok0)/N:+.2f})   赢 {w2} / 输 {l2}  χ²={chi2:.2f}'
      f' ({"SIG" if chi2 > 3.84 else "不显著"})')
print(f'  (对照:不含投影特征的 46 维版本为 Δ+0.00)')
