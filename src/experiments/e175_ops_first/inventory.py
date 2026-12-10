#!/usr/bin/env python3
"""e175:从 SParC train gold 统计 SQL 成分("原材料"),每个成分挑 2 个"问句 → gold SQL"用法示例,写成提示词清单。
示例只取 train 镜像集(420 段)未用到的库,保证在镜像上评测时不泄漏同库;dev 库与 train 库本就不相交。AST 判定成分。"""
import json, os, sys
from collections import Counter, defaultdict
sys.path[:0] = [os.getcwd(), 'src']
from mtsql.common import bootstrap_paths; bootstrap_paths()
from mtsql.data.loader import load_dialogues
import sqlglot
from sqlglot import exp

COMP = [  # (键, 名称, 用法提示)
    ('select', 'SELECT columns', 'return exactly the attributes the question asks for; a whole-entity question ("list/show the X") returns *'),
    ('distinct', 'DISTINCT', 'only when the question asks for different / distinct / unique values'),
    ('count', 'COUNT', '"how many", "number of", "count"'),
    ('sumavg', 'SUM / AVG', '"total", "sum of", "average", "mean"'),
    ('minmax', 'MIN / MAX', '"minimum / maximum", "lowest / highest value of"'),
    ('where_cmp', 'WHERE with = != > < >= <=', 'a condition on a value or a number ("in France", "older than 30", "not X")'),
    ('like', 'WHERE ... LIKE', '"contains", "starts with", "includes the word"'),
    ('between', 'WHERE ... BETWEEN', '"between A and B"'),
    ('andor', 'AND / OR', 'several conditions that must all hold (AND) or any of them (OR, "either ... or")'),
    ('in_sub', 'IN / NOT IN (subquery)', 'membership in another set ("who have ...", "that do not have any ...")'),
    ('scalar_sub', 'comparison with a subquery', 'compare to a computed value ("above the average", "the oldest")'),
    ('join', 'JOIN ... ON', 'the asked attributes or conditions live in different tables; join along foreign keys'),
    ('group', 'GROUP BY', '"for each", "per", "by", counts or aggregates per group'),
    ('having', 'HAVING', 'a condition on a per-group aggregate ("with more than 2 ...", "at least 3")'),
    ('order', 'ORDER BY ... ASC/DESC', '"sorted / ordered by", "in descending order", and superlatives with LIMIT'),
    ('limit', 'LIMIT', '"the most / least / highest / top k" (with ORDER BY)'),
    ('setop', 'INTERSECT / UNION / EXCEPT', '"both ... and ..." (INTERSECT), "or" across two queries (UNION), "but not / except" (EXCEPT)'),
]


def comps(sql):
    try: t = sqlglot.parse_one(sql, read='sqlite')
    except Exception: return None
    s = t if isinstance(t, exp.Select) else t.find(exp.Select)
    c = set(['select'])
    if t.find(exp.Distinct): c.add('distinct')
    if t.find(exp.Count): c.add('count')
    if t.find(exp.Sum) or t.find(exp.Avg): c.add('sumavg')
    if t.find(exp.Min) or t.find(exp.Max): c.add('minmax')
    for w in t.find_all(exp.Where):
        if any(isinstance(x, (exp.EQ, exp.NEQ, exp.GT, exp.GTE, exp.LT, exp.LTE)) for x in w.find_all(exp.Condition)): c.add('where_cmp')
        if w.find(exp.Like): c.add('like')
        if w.find(exp.Between): c.add('between')
        if w.find(exp.And) or w.find(exp.Or): c.add('andor')
        if w.find(exp.In): c.add('in_sub')
        if any(isinstance(x, (exp.EQ, exp.GT, exp.LT, exp.GTE, exp.LTE)) and x.find(exp.Subquery) for x in w.find_all(exp.Condition)): c.add('scalar_sub')
    if t.find(exp.Join): c.add('join')
    if t.find(exp.Group): c.add('group')
    if t.find(exp.Having): c.add('having')
    if t.find(exp.Order): c.add('order')
    if t.find(exp.Limit): c.add('limit')
    if isinstance(t, (exp.Union, exp.Intersect, exp.Except)) or t.find(exp.Union) or t.find(exp.Intersect) or t.find(exp.Except): c.add('setop')
    return c


def main():
    D = load_dialogues('sparc', 'train')
    mids = set(json.load(open('src/experiments/e147_train_mirror/mirror_ids.json')))
    mdb = {D[i]['database_id'] for i in mids}
    freq = Counter(); n = 0; pool = defaultdict(list)
    for i, d in enumerate(D):
        for j, t in enumerate(d['interaction']):
            c = comps(t['query'])
            if c is None: continue
            n += 1; freq.update(c)
            if i not in mids and d['database_id'] not in mdb:
                q = t['utterance'] if j == 0 else f"(previous question: {d['interaction'][j-1]['utterance']}) {t['utterance']}"
                pool_key = (0, j > 0, len(c), len(t['query']))
                for k in c: pool[k].append((pool_key, q, ' '.join(t['query'].split()), d['database_id']))
    for d in json.load(open('data/cosql/train.json')):                 # CoSQL train 同一批非镜像库的对话补示例
        if d['database_id'] in mdb: continue
        for j, t in enumerate(d['interaction']):
            c = comps(t['query'])
            if c is None or '|' in t['utterance'] or (j > 0 and '|' in d['interaction'][j-1]['utterance']): continue
            q = t['utterance'] if j == 0 else f"(previous question: {d['interaction'][j-1]['utterance']}) {t['utterance']}"
            for k in c: pool[k].append(((1, j > 0, len(c), len(t['query'])), q, ' '.join(t['query'].split()), d['database_id']))
    print(f'train gold {n} 句;镜像集用到 {len(mdb)} 个库,示例候选只取其余库')
    lines = ['SQL building blocks used in this benchmark (the raw materials), how often gold queries use them, when to use each, and gold examples (question -> SQL):']
    for k, name, use in COMP:
        # 优先"成分少、句子短"的示例,且两例来自不同库
        ex, seen = [], set()
        for _, q, s, db in sorted(pool[k], key=lambda x: x[0]):
            if db in seen or len(s) > 180: continue
            ex.append((q, s)); seen.add(db)
            if len(ex) == 2: break
        print(f'  {name:<30} {100*freq[k]/n:5.1f}%  示例 {len(ex)}')
        lines.append(f'\n[{name}] used in {100*freq[k]/n:.0f}% of gold queries. Use for: {use}.')
        for q, s in ex: lines.append(f'  Q: {q}\n  SQL: {s}')
    open('src/experiments/e175_ops_first/inventory.txt', 'w', encoding='utf-8').write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
