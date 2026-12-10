#!/usr/bin/env python3
"""e081 step 33 (Q2): official six metrics for the 7-candidate pool (e054 dropped) under the
intra-cluster rule, next to the 8-candidate pool. Both intra-cluster variants are reported because
they rank differently on the two pools."""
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
OUT = 'src/experiments/e081_contrastive'
SIGN = np.array([-1, 1, 1, -1, -1, 1], float)
_C = {}


def cols(sql, db):
    k = (db, sql)
    if k not in _C:
        e = executor.run(sql or '', db)
        _C[k] = None if e.status != 'ok' else tuple(c.lower() for c in e.columns)
    return _C[k]


def jac(a, b): return len(set(a) & set(b))/max(len(set(a) | set(b)), 1) if (a or b) else 0.0


def form(s):
    s = ' ' + re.sub(r'\s+', ' ', (s or '').strip().lower()) + ' '
    return np.array([int(s.count('select') > 1), int('distinct' in s), int(s.count(' join ') >= 2),
                     int(bool(re.search(r'\bgroup by\b', s))),
                     int(bool(re.search(r'\b(count|sum|avg|min|max)\s*\(', s))),
                     int(bool(re.search(r'\bas t\d\b', s)))], float)


def mk(pool, mode):
    def pick(r):
        g = defaultdict(list)
        for i in pool:
            if r['cands'][i]['sig'] is not None: g[r['cands'][i]['sig']].append(i)
        if not g: return pool[0]
        mem = g[max(g, key=lambda s: (len(g[s]), -min(g[s])))]
        if mode == 'naive' or len(mem) < 2: return min(mem)
        db = r['db_id']; C = {i: cols(r['cands'][i]['sql'], db) for i in mem}
        lv = [i for i in mem if C[i] is not None]
        if len(lv) < 2: return min(mem)
        if mode == 'majority':
            c = Counter(C[i] for i in lv)
            lv = [i for i in lv if C[i] == max(c.items(), key=lambda kv: kv[1])[0]]
        else:
            def tot(i): return sum(jac(C[i], C[j]) for j in lv if j != i)
            bs = max(tot(i) for i in lv); lv = [i for i in lv if abs(tot(i)-bs) < 1e-12]
        return max(lv, key=lambda i: (float(SIGN @ form(r['cands'][i]['sql'])), -i))
    return pick


Example.configuration('sparc'); dev = load_dialogues('sparc', 'dev')
CFG = [(list(range(8)), 'naive', '8候选 朴素'), (list(range(8)), 'medoid', '8候选 列名medoid+形式'),
       (list(range(8)), 'majority', '8候选 列名多数票+形式'),
       ([0, 2, 3, 4, 5, 6, 7], 'naive', '7候选 朴素'),
       ([0, 2, 3, 4, 5, 6, 7], 'medoid', '7候选 列名medoid+形式'),
       ([0, 2, 3, 4, 5, 6, 7], 'majority', '7候选 列名多数票+形式')]
res = []
for pool, mode, lab in CFG:
    pick = mk(pool, mode)
    byd = defaultdict(dict)
    for r in R: byd[int(r['dialog_id'])][r['turn_id']] = r['cands'][pick(r)]['sql'] or 'SELECT *'
    p = f'{OUT}/pred_p{len(pool)}_{mode}.sql'
    with open(p, 'w', encoding='utf-8') as f:
        for i in range(max(byd)+1):
            if i > 0: f.write('\n')
            for j in sorted(byd.get(i, {})): f.write(byd[i][j] + '\n')
    m = {}
    for tag, dbd in (('ts', 'database-testsuite'), ('ex', 'database')):
        Example.evaluator.change_database(os.path.join(dataset_dir('sparc'), dbd))
        qm_em, qm = Example.evaluator.accuracy(p, dev, f'{OUT}/dev_{tag}_p{len(pool)}_{mode}.txt', etype='all')
        im_em, im = _parse_im(f'{OUT}/dev_{tag}_p{len(pool)}_{mode}.txt')
        m[f'QM-{tag.upper()}'] = 100*qm; m[f'IM-{tag.upper()}'] = 100*im
        m['QM-EM'] = 100*qm_em; m['IM-EM'] = 100*im_em
    res.append((lab, m))
cs = ['QM-EM', 'QM-TS', 'QM-EX', 'IM-EM', 'IM-TS', 'IM-EX']
print('\n=== 官方六指标(SParC dev 全量,单一 Qwen3-8B,免训练,因果口径,无 gold)===')
print(f'{"配置":26s} ' + ' '.join(f'{c:>7s}' for c in cs))
for lab, m in res: print(f'{lab:26s} ' + ' '.join(f'{m[c]:7.2f}' for c in cs))
b = res[0][1]
print(f'\n{"相对 8候选朴素":26s} ' + ' '.join(f'{c:>7s}' for c in cs))
for lab, m in res[1:]:
    print(f'{lab:26s} ' + ' '.join(f'{m[c]-b[c]:+7.2f}' for c in cs))
