#!/usr/bin/env python3
"""e249 J5(train):投影习惯改写 P1 —— 顶层 SELECT 的 COUNT(DISTINCT 列) → COUNT(*)(train gold COUNT(*) 87.9%、COUNT(DISTINCT) 8.1%)。
不是等价改写(会改结果),按 H1b 式单向习惯检验:train 池投票输出(+H1b)上 触发 / 改对 / 改错(官方语义);
并分 单表 / 连表、问句含 distinct|different|unique 与否。用法:p1_j5.py train|dev(dev 只在 train 通过后一次)"""
import json, os, re, sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e193_baserate', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e163_first_error']
from mtsql.common import bootstrap_paths; bootstrap_paths()
import sqlglot
from sqlglot import exp
SPLIT = sys.argv[1] if len(sys.argv) > 1 else 'train'
DQ = re.compile(r'\b(distinct|different|unique|kinds? of|types? of)\b', re.I)


def p1(sql):
    try: t = sqlglot.parse_one((sql or '').replace('"', "'"), read='sqlite')
    except Exception: return None
    top = t if isinstance(t, exp.Select) else None
    if top is None: return None
    hit = False
    for e in top.expressions:
        for c in e.find_all(exp.Count):
            if isinstance(c.this, exp.Distinct) and c.find_ancestor(exp.Select) is top: c.set('this', exp.Star()); hit = True
    return t.sql(dialect='sqlite') if hit else None


def judge(a):
    s, g, db = a
    if SPLIT == 'dev':
        from first_error import ts
        return bool(ts((s, g, db)))
    import nodistinct as N
    from transform_probe import canon
    p = N.job((s or '', db))[1]; q = N.job((g, db))[1]
    return p is not None and q is not None and canon(p) == canon(q)


if SPLIT == 'train':
    rows = [json.loads(l) for l in open('src/experiments/e248_ops_check/train_pool_vote.jsonl')]
    Q = [t['question'] for t in map(json.loads, open('src/runs/e216_e055fp_firstA/traces.jsonl'))]
    keys = sorted(((str(t['dialog_id']), t['turn_id']) for t in map(json.loads, open('src/runs/e216_e055fp_firstA/traces.jsonl'))), key=lambda k: (int(k[0]), k[1]))
    QT = {(str(t['dialog_id']), t['turn_id']): t['question'] for t in map(json.loads, open('src/runs/e216_e055fp_firstA/traces.jsonl'))}
    Q = [QT[k] for k in keys]
else:
    raise SystemExit('dev 只在 train 通过后跑')
cand = [(i, p1(r['pred_sql'])) for i, r in enumerate(rows)]
cand = [(i, s) for i, s in cand if s]
with ProcessPoolExecutor(16) as ex:
    a = list(ex.map(judge, [(rows[i]['pred_sql'], rows[i]['gold'], rows[i]['db_id']) for i, _ in cand]))
    b = list(ex.map(judge, [(s, rows[i]['gold'], rows[i]['db_id']) for i, s in cand]))
C = Counter()
for (i, s), x, y in zip(cand, a, b):
    tag = ('连表' if ' join ' in rows[i]['pred_sql'].lower() else '单表') + ('·问句有 distinct 类词' if DQ.search(Q[i]) else '·无')
    C[tag, 'n'] += 1; C[tag, '对'] += y and not x; C[tag, '错'] += x and not y
    C['n'] += 1; C['对'] += y and not x; C['错'] += x and not y
print(f'train 池投票输出:P1 触发 {C["n"]} 轮,改对 {C["对"]} / 改错 {C["错"]}')
for tag in sorted({k[0] for k in C if isinstance(k, tuple)}): print(f'   {tag:<18} 触发 {C[tag, "n"]:>3}  对 {C[tag, "对"]:>3}  错 {C[tag, "错"]:>3}')
