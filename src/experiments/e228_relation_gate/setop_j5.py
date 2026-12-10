#!/usr/bin/env python3
"""e228 集合运算模板 J5:追问线索(否定 / also·both / or·include)× gold 写法(EXCEPT / NOT IN / INTERSECT / UNION / 其他);
gold 集合运算的第一个分支是否 = 上一轮 gold(继承型);模型(e055fp 单链、池)写法与对错。"""
import json, os, re, sys
from collections import Counter, defaultdict
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e221_follow_lesson']
from mtsql.common import bootstrap_paths; bootstrap_paths()
from mtsql.data.loader import load_dialogues
from diag import labels
import sqlglot
from sqlglot import exp

NEG = re.compile(r"\b(not|n't|never|without|other than|except|excluding|no longer|none)\b", re.I)
AND_ = re.compile(r'\b(also|both|as well)\b', re.I)
OR_ = re.compile(r'\b(or|include|in addition|together with)\b', re.I)

def form(sql):
    try: a = sqlglot.parse_one((sql or '').replace('"', "'"), read='sqlite')
    except Exception: return '?', None
    if isinstance(a, exp.Except): return 'EXCEPT', a
    if isinstance(a, exp.Intersect): return 'INTERSECT', a
    if isinstance(a, exp.Union): return 'UNION', a
    if any(isinstance(x.parent, exp.Not) for x in a.find_all(exp.In)) or any(isinstance(n.this, exp.In) for n in a.find_all(exp.Not)): return 'NOT IN', a
    if any(x.args.get('query') is not None for x in a.find_all(exp.In)): return 'IN 子查询', a
    return '平铺', a

norm = lambda s: ' '.join((s or '').lower().replace('"', "'").split())
def cue(q):
    if NEG.search(q): return '否定'
    if AND_.search(q): return 'also/both'
    if OR_.search(q): return 'or/include'
    return None

for split in ('train', 'dev'):
    D = load_dialogues('sparc', split)
    C = defaultdict(Counter); inh = Counter()
    for d in D:
        it = d['interaction']
        for j in range(1, len(it)):
            c = cue(it[j]['utterance'])
            if not c: continue
            f, a = form(it[j]['query']); C[c][f] += 1
            if f in ('EXCEPT', 'INTERSECT', 'UNION'):
                l = norm(a.this.sql(dialect='sqlite')); r = norm(a.expression.sql(dialect='sqlite')); p = norm(sqlglot.parse_one(it[j-1]['query'].replace('"', "'"), read='sqlite').sql(dialect='sqlite')) if it[j-1]['query'] else ''
                inh['一侧=上一轮 gold' if p in (l, r) else '两侧都不是上一轮'] += 1
    print(f'## {split} gold(全部追问):')
    for c, cnt in C.items():
        n = sum(cnt.values()); print(f'   {c:<10} {n:>4} 轮:' + ' / '.join(f'{k} {100*v/n:.0f}%' for k, v in cnt.most_common()))
    print(f'   gold 集合运算中:' + ' / '.join(f'{k} {v}' for k, v in inh.items()))
for split, run in (('train', 'e216_e055fp_firstA'), ('dev', 'e215d_e055fp_lessonfirst')):
    la, _ = labels(split)
    T = {(str(t['dialog_id']), int(t['turn_id'])): t for t in map(json.loads, open(f'src/runs/{run}/traces.jsonl'))}
    M = defaultdict(Counter)
    for (d, j), t in T.items():
        if j == 0 or cue(t['question']) != '否定': continue
        gf, _ = form(t['gold']); mf, _ = form(t['pred_sql'])
        M[gf][(mf, '对' if la((d, j)) else '错')] += 1
    print(f'## {split} e055fp 在"否定"线索追问上:gold 写法 → 模型写法(对/错)')
    for gf, cnt in M.items(): print(f'   gold {gf:<9} ' + ' / '.join(f'{m}{o} {v}' for (m, o), v in cnt.most_common(6)))
