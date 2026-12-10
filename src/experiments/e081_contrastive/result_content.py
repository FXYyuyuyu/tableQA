#!/usr/bin/env python3
"""e081 step 18: the execution RESULT as CONTENT, not just as a clustering key.

Everything measured so far used the result only for its SHAPE (n_rows, n_cols, empty) or its exact
SIGNATURE (same rows -> same cluster). Never used: the returned COLUMN NAMES, the returned VALUES,
and - crucially - GRADED similarity between candidates' result tables. Two candidates whose results
differ by one column are currently treated as completely unrelated.

Part 1: within-turn pairwise AUC of result-CONTENT signals (same metric as step 17).
Part 2: SOFT consensus - replace exact-signature clustering with graded result similarity, score
        each candidate by its total similarity to the others (a result-space medoid), pick argmax.
"""
import json, os, re, sys
from collections import defaultdict, Counter
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
from t2sql import executor

R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
N = len(R); POOL = list(range(8))
by = defaultdict(dict)
for r in R: by[r['dialog_id']][r['turn_id']] = r
STOP = set('the a an of in on for to is are what show me list all and or which how many with by '
           'that this these those do does did'.split())
_ATTR = ['name', 'code', 'abbreviation', 'id', 'title', 'city', 'country', 'age', 'population',
         'capacity', 'year', 'date', 'address', 'phone', 'price', 'size', 'type', 'status']
_COUNT = re.compile(r'\bhow many\b|\bnumber of\b|\bcount of\b|\btotal number\b', re.I)
_SUPER = re.compile(r'\b(most|least|highest|lowest|largest|smallest|maximum|minimum|oldest|'
                    r'youngest|biggest|cheapest|best|worst)\b', re.I)


def qtok(s): return {w for w in re.findall(r'[a-z]+', (s or '').lower()) if w not in STOP and len(w) > 2}


_EX = {}
def ex(sql, db):
    k = (db, sql)
    if k not in _EX:
        e = executor.run(sql or '', db)
        if e.status != 'ok':
            _EX[k] = None
        else:
            vals = set()
            for row in e.rows[:400]:
                for v in row:
                    if v != '': vals.add(v.lower())
            _EX[k] = {'cols': [c.lower() for c in e.columns],
                      'rows': frozenset(e.rows), 'vals': frozenset(vals),
                      'n': len(e.rows), 'nc': len(e.columns),
                      'numeric': all(re.fullmatch(r'-?\d+(\.\d+)?', v or '0') for row in e.rows[:50] for v in row) if e.rows else False}
    return _EX[k]


def jac(a, b): return len(a & b) / max(len(a | b), 1) if (a or b) else 0.0


# ---------------- Part 1: content signals ----------------
SIG = {}
def s(n, f): SIG[n] = f

s('结果列名∩问句', lambda c, q, o: len({w for cn in c['cols'] for w in re.split(r'[_\s]', cn) if len(w) > 2} & q)
                                   / max(len(q), 1))
s('结果列名含被问属性', lambda c, q, o: float(any(a in ' '.join(c['cols']) for a in o['asked'])) if o['asked'] else 0.5)
s('结果列名是ID/键(负)', lambda c, q, o: -float(any(cn in ('uid', 'id') or cn.endswith('id') or cn.endswith('code')
                                                 for cn in c['cols'])))
s('问句实体值出现在结果中', lambda c, q, o: len({v for v in c['vals'] if v in o['qlow']}) and 1.0 or 0.0)
s('结果值∩问句词', lambda c, q, o: len({w for v in c['vals'] for w in re.split(r'[_\s]', v) if len(w) > 2} & q)
                                  / max(len(q), 1))
s('计数问→1行1列', lambda c, q, o: float(c['n'] == 1 and c['nc'] == 1) if o['is_count'] else 0.5)
s('最值问→1行', lambda c, q, o: float(c['n'] == 1) if o['is_super'] else 0.5)
s('结果全为数字(负)', lambda c, q, o: -float(c['numeric']) if not o['is_count'] else 0.5)
s('结果行唯一率', lambda c, q, o: len(c['rows']) / max(c['n'], 1))
s('列数=被问属性数', lambda c, q, o: float(c['nc'] == max(len(o['asked']), 1)))
# --- graded cross-candidate result similarity (the new axis) ---
s('★行集与他候选平均Jaccard', lambda c, q, o: o['simrow'][id(c)])
s('★值集与他候选平均Jaccard', lambda c, q, o: o['simval'][id(c)])
s('★列名与他候选平均Jaccard', lambda c, q, o: o['simcol'][id(c)])

acc = {k: [0.0, 0] for k in SIG}; npair = 0
CTX = {}
for r in R:
    db = r['db_id']; q = qtok(r['question']); ql = (r['question'] or '').lower()
    asked = [a for a in _ATTR if re.search(r'\b' + a + r's?\b', ql)]
    E = [ex(c['sql'], db) for c in r['cands']]
    ok = [e for e in E if e]
    simrow, simval, simcol = {}, {}, {}
    for e in ok:
        others = [x for x in ok if x is not e]
        simrow[id(e)] = sum(jac(e['rows'], x['rows']) for x in others) / max(len(others), 1)
        simval[id(e)] = sum(jac(e['vals'], x['vals']) for x in others) / max(len(others), 1)
        simcol[id(e)] = sum(jac(set(e['cols']), set(x['cols'])) for x in others) / max(len(others), 1)
    o = {'asked': asked, 'qlow': ql, 'is_count': bool(_COUNT.search(ql)),
         'is_super': bool(_SUPER.search(ql)), 'simrow': simrow, 'simval': simval, 'simcol': simcol}
    CTX[(r['dialog_id'], r['turn_id'])] = (E, o, q)
    good = [i for i in POOL if r['cands'][i]['ts'] and E[i]]
    bad = [i for i in POOL if not r['cands'][i]['ts'] and r['cands'][i]['sql'] and E[i]]
    for a in good:
        for b in bad:
            npair += 1
            for nm, fn in SIG.items():
                va, vb = fn(E[a], q, o), fn(E[b], q, o)
                acc[nm][0] += 1.0 if va > vb else (0.5 if va == vb else 0.0)
                acc[nm][1] += 1
print(f'=== 结果内容信号:轮内配对 AUC ({npair} 对) ===')
print(f'  {"信号":28s} {"AUC":>7s}')
for a, nm in sorted(((v[0]/max(v[1],1), nm) for nm, v in acc.items()), key=lambda x: -abs(x[0]-0.5)):
    st = ' ***' if abs(a-0.5) > 0.05 else (' *' if abs(a-0.5) > 0.02 else '')
    print(f'  {nm:28s} {a:7.3f}{st}')

# ---------------- Part 2: soft consensus ----------------
def naive(r):
    g = defaultdict(list)
    for i in POOL:
        if r['cands'][i]['sig'] is not None: g[r['cands'][i]['sig']].append(i)
    return min(g[max(g, key=lambda s_: (len(g[s_]), -min(g[s_])))]) if g else 0


def soft(r, mode, pw=1.0):
    E, o, q = CTX[(r['dialog_id'], r['turn_id'])]
    live = [i for i in POOL if E[i] and E[i]['n'] > 0]
    if not live: return naive(r)
    best, bs = None, -1
    for i in live:
        tot = 0.0
        for j in live:
            if i == j: continue
            a, b = E[i], E[j]
            if mode == 'row': v = jac(a['rows'], b['rows'])
            elif mode == 'val': v = jac(a['vals'], b['vals'])
            elif mode == 'col': v = jac(set(a['cols']), set(b['cols']))
            else: v = (jac(a['rows'], b['rows']) + jac(a['vals'], b['vals'])
                       + jac(set(a['cols']), set(b['cols']))) / 3
            tot += v ** pw
        if tot > bs + 1e-12 or (abs(tot - bs) <= 1e-12 and best is not None and i < best):
            bs, best = tot, i
    return best


base = sum(r['cands'][naive(r)]['ts'] for r in R)
print(f'\n=== Part 2: 软共识(用 graded 结果相似度替代精确签名聚类)===')
print(f'  朴素最大簇(精确签名,现部署)   QM-TS {100*base/N:.2f}')
for mode, lab in [('row', '行集 Jaccard'), ('val', '值集 Jaccard'), ('col', '列名 Jaccard'),
                  ('all', '三者平均')]:
    for pw in ([1.0, 2.0, 4.0] if mode == 'all' else [1.0]):
        ok = w = l = 0
        for r in R:
            a = r['cands'][naive(r)]['ts']; b = r['cands'][soft(r, mode, pw)]['ts']
            ok += b; w += (b and not a); l += (a and not b)
        chi = (w - l) ** 2 / max(w + l, 1)
        tag = f'{lab} p={pw:g}' if mode == 'all' else lab
        print(f'  {tag:22s} QM-TS {100*ok/N:.2f}  (Δ {100*(ok-base)/N:+.2f})  赢{w:3d}/输{l:3d} '
              f' χ²={chi:.2f}{" SIG" if chi > 3.84 else ""}')
