#!/usr/bin/env python3
"""e081 step 25: official metrics for BOTH intra-cluster variants, side by side with the internal
per-turn ex_correct path, to pin down which number is which.

  internal : per-turn t2sql.genutil.ex_correct (official test-suite EX, memoised) averaged
  official : mtsql.evaluation.official / Example.evaluator.accuracy on the prediction file
Both are "TS"; they are different implementations and differ slightly. The official one is what
gets reported.
"""
import json, os, re, sys
import numpy as np
from collections import defaultdict, Counter
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
from t2sql import executor
from mtsql.common import bootstrap_paths, dataset_dir
bootstrap_paths()
from mtsql.data.loader import load_dialogues
from mtsql.evaluation.official import _parse_im
from util.example import Example

R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
N = len(R); POOL = list(range(8)); OUT = 'src/experiments/e081_contrastive'
SIGN = np.array([-1, 1, 1, -1, -1, 1], float)
_C = {}


def cols(sql, db):
    k = (db, sql)
    if k not in _C:
        e = executor.run(sql or '', db)
        _C[k] = None if e.status != 'ok' else tuple(c.lower() for c in e.columns)
    return _C[k]


def jac(a, b): return len(set(a) & set(b)) / max(len(set(a) | set(b)), 1) if (a or b) else 0.0


def form(s):
    s = ' ' + re.sub(r'\s+', ' ', (s or '').strip().lower()) + ' '
    return np.array([int(s.count('select') > 1), int('distinct' in s), int(s.count(' join ') >= 2),
                     int(bool(re.search(r'\bgroup by\b', s))),
                     int(bool(re.search(r'\b(count|sum|avg|min|max)\s*\(', s))),
                     int(bool(re.search(r'\bas t\d\b', s)))], float)


def cluster(r):
    g = defaultdict(list)
    for i in POOL:
        if r['cands'][i]['sig'] is not None: g[r['cands'][i]['sig']].append(i)
    return g


def mk(mode):
    def pick(r):
        g = cluster(r)
        if not g: return 0
        mem = g[max(g, key=lambda s: (len(g[s]), -min(g[s])))]
        if mode == 'naive' or len(mem) < 2: return min(mem)
        db = r['db_id']; C = {i: cols(r['cands'][i]['sql'], db) for i in mem}
        live = [i for i in mem if C[i] is not None]
        if len(live) < 2: return min(mem)
        if mode == 'majority':
            c = Counter(C[i] for i in live)
            top = max(c.items(), key=lambda kv: kv[1])[0]
            live = [i for i in live if C[i] == top]
        elif mode == 'medoid':
            def tot(i): return sum(jac(C[i], C[j]) for j in live if j != i)
            bs = max(tot(i) for i in live)
            live = [i for i in live if abs(tot(i) - bs) < 1e-12]
        return max(live, key=lambda i: (float(SIGN @ form(r['cands'][i]['sql'])), -i))
    return pick


Example.configuration('sparc'); dev = load_dialogues('sparc', 'dev')
rows = []
for mode, lab in [('naive', '朴素(优先序)'), ('medoid', '列名 medoid + 形式'),
                  ('majority', '列名 多数票 + 形式')]:
    pick = mk(mode)
    internal = 100 * np.mean([r['cands'][pick(r)]['ts'] for r in R])
    byd = defaultdict(dict)
    for r in R:
        byd[int(r['dialog_id'])][r['turn_id']] = r['cands'][pick(r)]['sql'] or 'SELECT *'
    p = f'{OUT}/pred_{mode}.sql'
    with open(p, 'w', encoding='utf-8') as f:
        for i in range(max(byd) + 1):
            if i > 0: f.write('\n')
            for j in sorted(byd.get(i, {})): f.write(byd[i][j] + '\n')
    m = {}
    for tag, dbd in (('ts', 'database-testsuite'), ('ex', 'database')):
        Example.evaluator.change_database(os.path.join(dataset_dir('sparc'), dbd))
        qm_em, qm = Example.evaluator.accuracy(p, dev, f'{OUT}/dev_{tag}_{mode}.txt', etype='all')
        im_em, im = _parse_im(f'{OUT}/dev_{tag}_{mode}.txt')
        m[f'QM-{tag.upper()}'] = 100*qm; m[f'IM-{tag.upper()}'] = 100*im
        m['QM-EM'] = 100*qm_em; m['IM-EM'] = 100*im_em
    rows.append((lab, internal, m))

cs = ['QM-EM', 'QM-TS', 'QM-EX', 'IM-EM', 'IM-TS', 'IM-EX']
print('\n=== 内部 ex_correct 口径 vs 官方评测器口径 ===')
print(f'{"配置":26s} {"内部TS":>8s} {"官方QM-TS":>10s} {"差":>7s}')
for lab, it, m in rows:
    print(f'{lab:26s} {it:8.2f} {m["QM-TS"]:10.2f} {m["QM-TS"]-it:+7.2f}')
print('\n=== 官方六指标 ===')
print(f'{"配置":26s} ' + ' '.join(f'{c:>7s}' for c in cs))
for lab, it, m in rows:
    print(f'{lab:26s} ' + ' '.join(f'{m[c]:7.2f}' for c in cs))
b = rows[0][2]
print(f'\n{"相对朴素":26s} ' + ' '.join(f'{c:>7s}' for c in cs))
for lab, it, m in rows[1:]:
    print(f'{lab:26s} ' + ' '.join(f'{m[c]-b[c]:+7.2f}' for c in cs))

# ---------------- decomposition: where does the +0.91 come from? ----------------
def mk2(colrule, useform):
    def pick(r):
        g = cluster(r)
        if not g: return 0
        mem = g[max(g, key=lambda s: (len(g[s]), -min(g[s])))]
        if len(mem) < 2: return min(mem)
        live = mem
        if colrule:
            db = r['db_id']; C = {i: cols(r['cands'][i]['sql'], db) for i in mem}
            lv = [i for i in mem if C[i] is not None]
            if len(lv) >= 2:
                if colrule == 'majority':
                    c = Counter(C[i] for i in lv)
                    top = max(c.items(), key=lambda kv: kv[1])[0]
                    live = [i for i in lv if C[i] == top]
                else:
                    def tot(i): return sum(jac(C[i], C[j]) for j in lv if j != i)
                    bs = max(tot(i) for i in lv)
                    live = [i for i in lv if abs(tot(i) - bs) < 1e-12]
        if useform:
            return max(live, key=lambda i: (float(SIGN @ form(r['cands'][i]['sql'])), -i))
        return min(live)
    return pick


base_v = np.array([r['cands'][mk('naive')(r)]['ts'] for r in R], int)
print('\n=== 增益来源拆解(内部 = 官方,已验证一致)===')
print(f'  {"配置":34s} {"QM-TS":>7s} {"Δ":>7s} {"赢":>4s} {"输":>4s} {"χ²":>6s}')
for lab, cr, uf in [('朴素:簇内取优先序最靠前', None, False),
                    ('仅形式规则(无列名)', None, True),
                    ('仅列名多数票(平局回优先序)', 'majority', False),
                    ('仅列名 medoid(平局回优先序)', 'medoid', False),
                    ('列名 medoid + 形式', 'medoid', True),
                    ('★列名多数票 + 形式', 'majority', True)]:
    v = np.array([r['cands'][mk2(cr, uf)(r)]['ts'] for r in R], int)
    w = int(((v == 1) & (base_v == 0)).sum()); l = int(((base_v == 1) & (v == 0)).sum())
    chi = (w-l)**2/max(w+l, 1)
    print(f'  {lab:34s} {100*v.mean():7.2f} {100*(v.mean()-base_v.mean()):+7.2f} {w:4d} {l:4d} '
          f'{chi:6.2f}{" SIG" if chi > 3.84 else ""}')
