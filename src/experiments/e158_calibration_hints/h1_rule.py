#!/usr/bin/env python3
"""e158-B:H1(只用于排序的聚合不入 SELECT)确定性改写。train 上选变体,dev 只跑一次(完整栈最终 SQL 上后处理)。
改写:顶层 SELECT 中的聚合项若同时出现在顶层 ORDER BY,且 SELECT 还有非聚合项 → 删去该聚合项。
变体:H1a 无条件;H1b 仅当问句不含计数/数量类请求词(number|how many|count|total|amount|sum|average|avg)。"""
import json, os, re, sys
from collections import Counter, defaultdict
sys.path.insert(0, 'src/experiments/e149_oracle_anatomy')
import anatomy as A
import sqlglot
from sqlglot import exp
from mtsql.data.loader import load_dialogues
ASK = re.compile(r'\b(number|numbers|how many|count|counts|total|amount|sum|average|avg|mean)\b', re.I)


def rewrite(sql, q, cond):
    try: t = sqlglot.parse_one(sql, read='sqlite')
    except Exception: return None
    s = t if isinstance(t, exp.Select) else None
    if s is None or not s.args.get('order'): return None
    if cond and ASK.search(q): return None
    oaggs = {a.sql().lower() for o in s.args['order'].expressions for a in o.find_all(exp.AggFunc)}
    oalias = {o.this.name.lower() for o in s.args['order'].expressions if isinstance(o.this, exp.Column)}
    keep, drop = [], []
    for e in s.expressions:
        inner = e.this if isinstance(e, exp.Alias) else e
        is_agg = isinstance(inner, exp.AggFunc)
        hit = is_agg and (inner.sql().lower() in oaggs or (isinstance(e, exp.Alias) and e.alias.lower() in oalias))
        (drop if hit else keep).append(e)
    if not drop or not keep or any(x.find(exp.AggFunc) for x in keep): return None
    # ORDER BY 若引用了被删项的别名,改回聚合表达式
    for e in drop:
        if isinstance(e, exp.Alias):
            for o in s.args['order'].expressions:
                if isinstance(o.this, exp.Column) and o.this.name.lower() == e.alias.lower(): o.set('this', e.this.copy())
    s.set('expressions', keep)
    return t.sql(dialect='sqlite')


def main():
    D = load_dialogues('sparc', 'train')
    print('train gold 上的一致性(改写 gold 后与原 gold 相同 = 该习惯下 gold 本就不含排序聚合):')
    for name, cond in (('H1a 无条件', False), ('H1b 问句未要计数', True)):
        # 在 gold 上:可改写 = gold 违反该习惯(gold 保留了排序聚合)。适用面 = gold 有 ORDER BY 聚合且 SELECT 有非聚合项
        viol = app = 0
        for d in D:
            for t in d['interaction']:
                g = t['query']
                try: tr = sqlglot.parse_one(g, read='sqlite')
                except Exception: continue
                s = tr if isinstance(tr, exp.Select) else None
                if s is None or not s.args.get('order'): continue
                if not any(o.find(exp.AggFunc) for o in s.args['order'].expressions): continue
                if not any(not e.find(exp.AggFunc) for e in s.expressions): continue
                if cond and ASK.search(t['utterance']): continue
                app += 1; viol += rewrite(g, t['utterance'], cond) is not None
        print(f'  {name:<16} 适用 {app} 轮,gold 保留排序聚合(改写会伤)的 {viol}({100*viol/max(app,1):.1f}%)')


if __name__ == '__main__':
    main()
