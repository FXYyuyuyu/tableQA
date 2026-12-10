#!/usr/bin/env python3
"""e159-A:测试库相关的写法习惯——train gold 的偏好 vs 我们(dev 现役 H1b 后最终答案、train 镜像 8 链)的偏好。零 GPU,不改写。

S1 分组键:投影含名称类列 + 聚合 + GROUP BY,按"名称列"还是"主键/id 列"分组
S2 否定集合:否定问句里用 NOT IN 子查询 / EXCEPT / NOT EXISTS / 其它
S3 NOT IN 的比较键:NOT IN 左侧列是名称类还是 id 类
S4 "也 / 都"类:INTERSECT / IN 子查询 / 其它
S5 最值:ORDER BY … LIMIT 1 / = (SELECT MAX/MIN) (并列时语义不同)
"""
import json, os, re, sys
from collections import Counter, defaultdict
sys.path.insert(0, 'src/experiments/e149_oracle_anatomy')
import anatomy as A
import sqlglot
from sqlglot import exp
from mtsql.data.loader import load_dialogues

NEG = re.compile(r"\b(not|never|without|except|no|n't|other than|excluding)\b", re.I)
BOTH = re.compile(r'\b(also|both|and also|as well)\b', re.I)
SUP = re.compile(r'\b(most|least|highest|lowest|largest|smallest|max|min|maximum|minimum|oldest|youngest|greatest|fewest|top)\b', re.I)
isname = lambda c: bool(re.search(r'name', c, re.I))
isid = lambda c: bool(re.search(r'(^|_)id$|id$|_code$|^code$', c, re.I))


def P(s):
    try: return sqlglot.parse_one(s, read='sqlite')
    except Exception: return None


def top(t): return t if isinstance(t, exp.Select) else None


def s1(t, q):
    s = top(t)
    if s is None or not s.args.get('group') or not any(e.find(exp.AggFunc) for e in s.expressions): return None
    proj = [c.name for e in s.expressions if not e.find(exp.AggFunc) for c in e.find_all(exp.Column)]
    if not any(isname(c) for c in proj): return None
    g = [c.name for x in s.args['group'].expressions for c in x.find_all(exp.Column)]
    if any(isname(c) for c in g) and not any(isid(c) for c in g): return '按名称'
    if any(isid(c) for c in g) and not any(isname(c) for c in g): return '按id'
    return '混合/其它'


def _not_in_sub(t):
    return any(isinstance(n.this, exp.In) and n.this.args.get('query') for n in t.find_all(exp.Not))


def _in_sub(t):
    notin = {id(n.this) for n in t.find_all(exp.Not) if isinstance(n.this, exp.In)}
    return any(i.args.get('query') and id(i) not in notin for i in t.find_all(exp.In))


def s2(t, q):
    if not NEG.search(q) or t is None: return None
    if t.find(exp.Except): return 'EXCEPT'
    if _not_in_sub(t): return 'NOT IN'
    if any(isinstance(n.this, exp.Exists) for n in t.find_all(exp.Not)): return 'NOT EXISTS'
    return None


def s3(t, q):
    if t is None: return None
    for n in t.find_all(exp.Not):
        i = n.this
        if isinstance(i, exp.In) and i.args.get('query') and isinstance(i.this, exp.Column):
            c = i.this.name
            return '名称' if isname(c) else ('id' if isid(c) else '其它')
    return None


def s4(t, q):
    if not BOTH.search(q) or t is None: return None
    if t.find(exp.Intersect): return 'INTERSECT'
    if _in_sub(t): return 'IN 子查询'
    return None


def s5(t, q):
    if not SUP.search(q) or t is None: return None
    s = top(t)
    lim = bool(s is not None and s.args.get('limit') and s.args.get('order'))
    sub = any(isinstance(e.expression, exp.Subquery) and e.expression.find(exp.Max, exp.Min) for e in t.find_all(exp.EQ))
    if lim and not sub: return 'ORDER BY LIMIT'
    if sub and not lim: return '= (SELECT MAX/MIN)'
    return None


SS = {'S1 分组键(投影含名称)': s1, 'S2 否定集合': s2, 'S3 NOT IN 比较键': s3, 'S4 也/都': s4, 'S5 最值': s5}


def dist(pairs):
    c = Counter(v for v in pairs if v is not None); n = sum(c.values())
    return n, ' / '.join(f'{k} {100*v/n:.0f}%' for k, v in c.most_common()) if n else '—'


def main():
    D = load_dialogues('sparc', 'train')
    gold = defaultdict(list)
    for d in D:
        for t in d['interaction']:
            tr = P(t['query'])
            for name, f in SS.items(): gold[name].append(f(tr, t['utterance']))
    keys, META, SQL, _ = A.load('train')
    mids = json.load(open('src/experiments/e147_train_mirror/mirror_ids.json'))
    QT = {k: D[mids[int(k[0])]]['interaction'][k[1]]['utterance'] for k in keys}
    mine_tr = defaultdict(list)
    for k in keys:
        for n in A.NM:
            tr = P(SQL[(n, k)])
            for name, f in SS.items(): mine_tr[name].append(f(tr, QT[k]))
    R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
    by = defaultdict(dict)
    for r in R: by[int(r['dialog_id'])][r['turn_id']] = None
    lines = [l.rstrip('\n') for l in open('src/experiments/e158_calibration_hints/out/pred_X_H1b.sql', encoding='utf-8')]
    it = iter(lines); pred = []
    for i in range(max(by) + 1):
        if i > 0: next(it)
        for j in sorted(by.get(i, {})): pred.append(next(it))
    dev_g, dev_p = defaultdict(list), defaultdict(list)
    for r, s in zip(R, pred):
        tg, tp = P(r['gold']), P(s)
        for name, f in SS.items(): dev_g[name].append(f(tg, r['question'])); dev_p[name].append(f(tp, r['question']))
    for name in SS:
        print(f'\n{name}')
        for lab, x in (('train gold', gold[name]), ('train 镜像 8 链', mine_tr[name]), ('dev gold', dev_g[name]), ('dev 现役答案', dev_p[name])):
            n, s = dist(x); print(f'  {lab:<14} n={n:<5} {s}')


if __name__ == '__main__':
    main()
