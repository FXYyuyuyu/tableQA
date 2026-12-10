#!/usr/bin/env python3
"""e210:D4(全部信息 → SELECT *)/ D3(different 且无数量词 → 不应有 COUNT)在 T1 池最终答案(简化数票代表)上的触发;
D4 改写:单表查询的 SELECT 列表换成 *;多表时换成主表(FROM 第一张表)的 别名.*。D3 只统计触发与胜出对错(改写方式不唯一,先看作用面)。"""
import os, re, sys
from collections import defaultdict
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e202_post_checks', 'src/experiments/e193_baserate', 'src/experiments/e149_oracle_anatomy']
import j5 as J
import nodistinct as N
from transform_probe import canon
import sqlglot
from sqlglot import exp
for split in sys.argv[1:] or ['train']:
    d = J.build(split); keys = d['keys']; P = d['P']; META = d['META']
    f4 = f3 = w = l = 0; ex = []
    for k in keys:
        q = ' ' + d['Q'][k].lower() + ' '
        g = defaultdict(list)
        for n in P:
            if d['SIG'][(n, k)] is not None: g[d['SIG'][(n, k)]].append(n)
        if not g: continue
        win = max(g, key=lambda s: (len(g[s]), -min(P.index(n) for n in g[s])))
        rep = max(g[win], key=lambda n: (d['FORM'][(n, k)], -P.index(n))); sql = d['SQ'][(rep, k)]
        try: t = sqlglot.parse_one(sql, read='sqlite'); s = t if isinstance(t, exp.Select) else t.find(exp.Select)
        except Exception: continue
        if s is None: continue
        star = any(isinstance(e, exp.Star) or (isinstance(e, exp.Column) and isinstance(e.this, exp.Star)) for e in s.expressions)
        if re.search(r'all (the )?(information|info|details)|everything about|all the data|full (information|details)', q) and not star and not any(e.find(exp.AggFunc) for e in s.expressions):
            f4 += 1
            tb = s.args['from'].this; a = tb.alias_or_name if isinstance(tb, exp.Table) else None
            new = s.copy(); new.set('expressions', [exp.Star()] if not s.args.get('joins') else [exp.Column(this=exp.Star(), table=exp.to_identifier(a))])
            ns = new.sql(dialect='sqlite') if t is s else t.sql(dialect='sqlite').replace(s.sql(dialect='sqlite'), new.sql(dialect='sqlite'))
            r1 = N.job((ns, META[k]['db']))[1]; rg = N.job((META[k]['gold'], META[k]['db']))[1]
            nv = r1 is not None and rg is not None and canon(r1) == canon(rg); ov = d['lab'](rep, k)
            w += nv and not ov; l += ov and not nv
            if len(ex) < 6: ex.append((d['Q'][k][:70], sql[:100], ns[:100], ov, nv))
        if re.search(r'\bdifferent\b', q) and not re.search(r'how many|number of|count', q) and any(e.find(exp.Count) for e in s.expressions):
            f3 += 1
    print(f'## {split}:D4 触发 {f4},改写后 错→对 {w} / 对→错 {l};D3 触发 {f3}')
    for e in ex: print('  ', e)
