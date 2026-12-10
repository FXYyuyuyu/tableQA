#!/usr/bin/env python3
"""e158-E J5:排序方向默认升序(H7)。适用 = 顶层有 ORDER BY、无 LIMIT、问句无方向词。gold 做法 = 升序(无 DESC)。"""
import json, os, re, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src']
from mtsql.common import bootstrap_paths; bootstrap_paths()
import sqlglot
from sqlglot import exp
from mtsql.data.loader import load_dialogues
DIR = re.compile(r'\b(desc|descending|decreasing|reverse|highest|largest|most|greatest|biggest|richest|latest|newest|recent|top|high to low|largest to smallest|asc|ascending|increasing|lowest|smallest|least|fewest|earliest|oldest|youngest|low to high|alphabetical|first)\b', re.I)


def state(sql, q):
    """None=不适用;True=升序;False=含 DESC。"""
    try: t = sqlglot.parse_one(sql, read='sqlite')
    except Exception: return None
    s = t if isinstance(t, exp.Select) else None
    if s is None or not s.args.get('order') or s.args.get('limit') or DIR.search(q): return None
    return not any(o.args.get('desc') for o in s.args['order'].expressions)


def to_asc(sql):
    t = sqlglot.parse_one(sql, read='sqlite')
    for o in t.args['order'].expressions: o.set('desc', False)
    return t.sql(dialect='sqlite')


def ts(a):
    from t2sql.genutil import ex_correct
    s, g, db = a
    try: return int(bool(ex_correct(s, g, db)))
    except Exception: return 0


def main():
    D = load_dialogues('sparc', 'train'); c = Counter()
    for d in D:
        for t in d['interaction']:
            v = state(t['query'], t['utterance'])
            if v is not None: c[v] += 1
    n = c[True] + c[False]
    print(f'train gold:有 ORDER BY、无 LIMIT、问句无方向词 {n} 轮,其中升序 {c[True]}({100*c[True]/max(n,1):.1f}%)')
    R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
    by = defaultdict(dict)
    for r in R: by[int(r['dialog_id'])][r['turn_id']] = None
    lines = [l.rstrip('\n') for l in open('src/experiments/e160_shape_values/out/pred_e160_A.sql', encoding='utf-8')]
    it = iter(lines); pred = []
    for i in range(max(by) + 1):
        if i > 0: next(it)
        for j in sorted(by.get(i, {})): pred.append(next(it))
    cand = [q for q, (s, r) in enumerate(zip(pred, R)) if state(s, r['question']) is False]
    new = {q: to_asc(pred[q]) for q in cand}
    with ProcessPoolExecutor(max_workers=16) as ex:
        a = list(ex.map(ts, [(pred[q], R[q]['gold'], R[q]['db_id']) for q in cand]))
        b = list(ex.map(ts, [(new[q], R[q]['gold'], R[q]['db_id']) for q in cand]))
    win = sum(y > x for x, y in zip(a, b)); loss = sum(y < x for x, y in zip(a, b))
    print(f'dev 现役部署(含 H1b)中适用且用了 DESC 的 {len(cand)} 轮:改成升序后 改对 {win} / 改错 {loss}(净 {win-loss:+d})')
    for q, x, y in zip(cand, a, b):
        print(f'   {"改对" if y > x else ("改错" if y < x else "不变")}  {R[q]["question"][:80]}')


if __name__ == '__main__':
    main()
