#!/usr/bin/env python3
"""e081 step 19: guard against a FALSE NEGATIVE. Several result-content signals only apply under a
question condition ("how many" -> 1x1; superlative -> 1 row; asked attribute -> that column). In
step 18 they defaulted to 0.5 off-condition, which dilutes AUC toward 0.5 no matter how strong they
are on-condition. Re-measure each ON ITS OWN CONDITIONING SUBSET only."""
import json, os, re, sys
from collections import defaultdict
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
from t2sql import executor

R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
POOL = list(range(8))
_ATTR = ['name', 'code', 'abbreviation', 'id', 'title', 'city', 'country', 'age', 'population',
         'capacity', 'year', 'date', 'address', 'phone', 'price', 'size', 'type', 'status']
_COUNT = re.compile(r'\bhow many\b|\bnumber of\b|\bcount of\b|\btotal number\b', re.I)
_SUPER = re.compile(r'\b(most|least|highest|lowest|largest|smallest|maximum|minimum|oldest|'
                    r'youngest|biggest|cheapest|best|worst)\b', re.I)
STOP = set('the a an of in on for to is are what show me list all and or which how many with by '
           'that this these those do does did'.split())

_EX = {}
def ex(sql, db):
    k = (db, sql)
    if k not in _EX:
        e = executor.run(sql or '', db)
        _EX[k] = None if e.status != 'ok' else {
            'cols': [c.lower() for c in e.columns], 'n': len(e.rows), 'nc': len(e.columns),
            'vals': frozenset(v.lower() for row in e.rows[:400] for v in row if v != '')}
    return _EX[k]


TESTS = {
 '计数问 → 结果1行1列':      (lambda ql: bool(_COUNT.search(ql)),  lambda c, ql, ak: float(c['n'] == 1 and c['nc'] == 1)),
 '计数问 → 结果为单数字':      (lambda ql: bool(_COUNT.search(ql)),  lambda c, ql, ak: float(c['nc'] == 1 and c['n'] == 1)),
 '最值问 → 结果1行':         (lambda ql: bool(_SUPER.search(ql)),  lambda c, ql, ak: float(c['n'] == 1)),
 '最值问 → 结果≤3行':        (lambda ql: bool(_SUPER.search(ql)),  lambda c, ql, ak: float(c['n'] <= 3)),
 '问属性 → 列名含该属性':      (lambda ql: True,                     lambda c, ql, ak: float(any(a in ' '.join(c['cols']) for a in ak))),
 '问属性 → 列数=属性数':      (lambda ql: True,                     lambda c, ql, ak: float(c['nc'] == len(ak))),
 '问句提到值 → 该值在结果中':   (lambda ql: True,                     lambda c, ql, ak: float(any(v in ql for v in c['vals']))),
}
COND_ASK = {'问属性 → 列名含该属性', '问属性 → 列数=属性数'}
COND_VAL = {'问句提到值 → 该值在结果中'}

acc = {k: [0.0, 0, 0] for k in TESTS}   # hits, pairs, turns
for r in R:
    db = r['db_id']; ql = (r['question'] or '').lower()
    ak = [a for a in _ATTR if re.search(r'\b' + a + r's?\b', ql)]
    E = [ex(c['sql'], db) for c in r['cands']]
    good = [i for i in POOL if r['cands'][i]['ts'] and E[i]]
    bad = [i for i in POOL if not r['cands'][i]['ts'] and r['cands'][i]['sql'] and E[i]]
    if not good or not bad: continue
    for nm, (cond, fn) in TESTS.items():
        if not cond(ql): continue
        if nm in COND_ASK and not ak: continue
        acc[nm][2] += 1
        for a in good:
            for b in bad:
                va, vb = fn(E[a], ql, ak), fn(E[b], ql, ak)
                acc[nm][0] += 1.0 if va > vb else (0.5 if va == vb else 0.0)
                acc[nm][1] += 1

print('=== 条件性结果信号:仅在条件成立的子集上测(避免被 0.5 默认值稀释)===')
print(f'  {"信号":26s} {"AUC":>7s} {"配对数":>8s} {"适用轮数":>8s}')
for nm, (h, n, t) in sorted(acc.items(), key=lambda x: -abs(x[1][0]/max(x[1][1],1)-0.5)):
    if n == 0:
        print(f'  {nm:26s} {"n/a":>7s} {0:8d} {t:8d}'); continue
    a = h/n
    st = ' ***' if abs(a-0.5) > 0.05 else (' *' if abs(a-0.5) > 0.02 else '')
    print(f'  {nm:26s} {a:7.3f} {n:8d} {t:8d}{st}')
