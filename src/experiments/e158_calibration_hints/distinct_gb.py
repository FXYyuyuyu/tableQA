#!/usr/bin/env python3
"""e158-D:把顶层 SELECT DISTINCT(无聚合、无 GROUP BY)改写成 GROUP BY 去重——测量(不采用)。
train gold:问句含 distinct/unique/different/without duplicates 时,gold 去重写法分布;dev:对现役最终 SQL(H1b 后)改写的输赢。"""
import json, os, re, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src']
from mtsql.common import bootstrap_paths
bootstrap_paths()
import sqlglot
from sqlglot import exp
from mtsql.data.loader import load_dialogues
from t2sql.genutil import ex_correct
CUE = re.compile(r'\b(distinct|unique|different|without duplicates?|no duplicates?)\b', re.I)


def style(sql):
    try: t = sqlglot.parse_one(sql, read='sqlite')
    except Exception: return '无法解析'
    s = t if isinstance(t, exp.Select) else None
    if s is None: return '集合运算等'
    if s.args.get('distinct'): return 'DISTINCT'
    if s.args.get('group') and not any(e.find(exp.AggFunc) for e in s.expressions): return 'GROUP BY 去重'
    return '不去重'


def to_gb(sql):
    try: t = sqlglot.parse_one(sql, read='sqlite')
    except Exception: return None
    s = t if isinstance(t, exp.Select) else None
    if s is None or not s.args.get('distinct') or s.args.get('group'): return None
    if any(e.find(exp.AggFunc) for e in s.expressions) or any(isinstance(e, exp.Star) for e in s.expressions): return None
    s.set('distinct', None)
    s.set('group', exp.Group(expressions=[(e.this if isinstance(e, exp.Alias) else e).copy() for e in s.expressions]))
    return t.sql(dialect='sqlite')


def ts(a):
    s, g, db = a
    try: return int(bool(ex_correct(s, g, db)))
    except Exception: return 0


def main():
    D = load_dialogues('sparc', 'train'); c_cue = Counter(); c_all = Counter()
    for d in D:
        for t in d['interaction']:
            st = style(t['query']); c_all[st] += 1
            if CUE.search(t['utterance']): c_cue[st] += 1
    n = sum(c_cue.values())
    print(f'train gold,问句含 distinct/unique/different 等 {n} 轮:' + ' / '.join(f'{k} {v}({100*v/n:.0f}%)' for k, v in c_cue.most_common()))
    n = sum(c_all.values())
    print(f'train gold 全部 {n} 轮:' + ' / '.join(f'{k} {v}({100*v/n:.1f}%)' for k, v in c_all.most_common()))
    R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
    by = defaultdict(dict)
    for r in R: by[int(r['dialog_id'])][r['turn_id']] = None
    lines = [l.rstrip('\n') for l in open('src/experiments/e158_calibration_hints/out/pred_X_H1b.sql', encoding='utf-8')]
    it = iter(lines); pred = []
    for i in range(max(by) + 1):
        if i > 0: next(it)
        for j in sorted(by.get(i, {})): pred.append(next(it))
    ch = [(q, to_gb(pred[q])) for q in range(len(R))]
    ch = [(q, s) for q, s in ch if s]
    with ProcessPoolExecutor(max_workers=16) as ex:
        a = list(ex.map(ts, [(pred[q], R[q]['gold'], R[q]['db_id']) for q, _ in ch]))
        b = list(ex.map(ts, [(s, R[q]['gold'], R[q]['db_id']) for q, s in ch]))
    win = sum(1 for x, y in zip(a, b) if y > x); loss = sum(1 for x, y in zip(a, b) if y < x)
    print(f'\ndev 现役最终 SQL 中可改写(顶层 DISTINCT、无聚合)的 {len(ch)} 轮:改写后 TS 改对 {win} / 改错 {loss}(净 {win-loss:+d},{100*(win-loss)/len(R):+.2f}pp)')
    for (q, s), x, y in zip(ch, a, b):
        if x != y: print(f'   {"改对" if y > x else "改错"} {R[q]["question"][:60]} | gold: {R[q]["gold"][:90]}')


if __name__ == '__main__':
    main()
