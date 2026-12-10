#!/usr/bin/env python3
"""e276:写法选择是数据集习惯还是模型偏好 —— 同一选择点上 gold(train / dev)与我们 8 链候选(train 镜像 / dev)的比例。
(1) 分组键:SELECT 恰一个非聚合列 + GROUP BY 一列 时,按所选列 vs 按主键(选的是别的列);
(2) IN / NOT IN 子查询比较的列:键列(主键或外键)vs 非键列(如名字);
(3) 集合运算:含 INTERSECT / EXCEPT 的比例 vs 用 IN / NOT IN 子查询的比例(在含"两组条件取交 / 差"的轮里粗略对照)。"""
import json, os, sys
from collections import Counter
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e275_em_canon']
from mtsql.common import bootstrap_paths; bootstrap_paths()
from mtsql.data.loader import load_dialogues
import sqlglot
from sqlglot import exp
import rules as RU
KEYS = {}


def keys(db):
    if db not in KEYS:
        tabs, cols, pk, fk = RU._schema(db)
        k = {(t, c) for t, v in pk.items() for c in v} | {a for a, b in fk} | {b for a, b in fk}
        KEYS[db] = (tabs, cols, pk, {c for t, c in k})
    return KEYS[db]


def feats(sql, db):
    out = []
    try: a = sqlglot.parse_one((sql or '').replace('"', "'"), read='sqlite')
    except Exception: return out
    if a is None: return out
    tabs, cols, pk, kc = keys(db)
    for s in a.find_all(exp.Select):
        g = s.args.get('group'); nonagg = [e for e in s.expressions if not e.find(exp.AggFunc)]
        if g and len(g.expressions) == 1 and isinstance(g.expressions[0], exp.Column) and len(nonagg) == 1 and isinstance(nonagg[0], exp.Column):
            gc, sc = g.expressions[0].name.lower(), nonagg[0].name.lower()
            pkset = {c for v in pk.values() for c in v}
            out.append(('分组键', '按所选列' if gc == sc else '按主键' if gc in pkset else '按其他列'))
    for node in a.find_all(exp.In):
        if node.args.get('query') is not None and isinstance(node.this, exp.Column):
            out.append(('IN 子查询比较列', '键列' if node.this.name.lower() in kc else '非键列(名字等)'))
    if a.find(exp.Intersect) or a.find(exp.Except): out.append(('集合运算', 'INTERSECT/EXCEPT'))
    elif any(n.args.get('query') is not None for n in a.find_all(exp.In)): out.append(('集合运算', 'IN/NOT IN 子查询'))
    return out


def tally(pairs):
    c = Counter(); tot = Counter()
    for sql, db in pairs:
        for k, v in feats(sql, db): c[(k, v)] += 1; tot[k] += 1
    return {k: {v: f'{100*n/tot[k]:.1f}%' for (k2, v), n in sorted(c.items()) if k2 == k} | {'n': tot[k]} for k in tot}


for sp in ('train', 'dev'):
    G = [(t['query'], d['database_id']) for d in load_dialogues('sparc', sp) for t in d['interaction']]
    print(f'== {sp} gold:', tally(G))
T = json.load(open('src/experiments/e273_select_train/cache_train.json'))
print('== train 镜像 8 链候选:', tally([(c['sql'], t['db']) for t in T for c in t['cands'] if c['sql']]))
T = json.load(open('src/experiments/e273_select_train/cache_dev.json'))
print('== dev 8 链候选:', tally([(c['sql'], t['db']) for t in T for c in t['cands'] if c['sql']]))
