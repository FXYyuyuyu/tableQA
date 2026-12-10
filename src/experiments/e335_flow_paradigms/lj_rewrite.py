#!/usr/bin/env python3
"""e335 差集写法(零 GPU):部署池胜者含 LEFT JOIN … IS NULL 的轮，确定性改写为 NOT IN(反连接，原库结果除 NULL 键外等价)后的 TS 对错。
改写:SELECT … FROM A a LEFT JOIN B b ON a.k = b.k2 WHERE b.x IS NULL [AND …] → SELECT … FROM A a WHERE a.k NOT IN (SELECT k2 FROM B) [AND …];
b 在其余位置被引用则不改。用法:lj_rewrite.py <sparc|cosql> <train|dev>"""
import os, sys, re, json
os.environ.update(UGROUND='1', IXPREF='1', NOJ2='1', NOR4PREF='1')
import sqlglot
from sqlglot import exp
ds, sp = sys.argv[1], sys.argv[2]
sys.argv = [sys.argv[0], ds, sp]
exec(open('src/experiments/e335_flow_paradigms/first_turn.py').read().split("T = S.set_ctx(A)")[0])


def lj2notin(sql):
    try: a = sqlglot.parse_one(sql, read='sqlite')
    except Exception: return None
    if not isinstance(a, exp.Select): return None
    js = a.args.get('joins') or []
    for j in js:
        if (j.side or '').upper() != 'LEFT' or not isinstance(j.args.get('on'), exp.EQ): continue
        on = j.args['on']; bt = j.this; ba = (bt.alias_or_name or bt.name).lower()
        l, r = on.this, on.expression
        if not (isinstance(l, exp.Column) and isinstance(r, exp.Column)): continue
        if (l.table or '').lower() == ba: l, r = r, l
        if (r.table or '').lower() != ba: continue
        w = a.args.get('where')
        if not w: continue
        conj = list(w.this.flatten()) if isinstance(w.this, exp.And) else [w.this]
        nul = [c for c in conj if isinstance(c, exp.Is) and isinstance(c.this, exp.Column) and (c.this.table or '').lower() == ba]
        if len(nul) != 1: continue
        rest = [c for c in conj if c is not nul[0]]
        others = [c for c in a.find_all(exp.Column) if (c.table or '').lower() == ba and c is not r and c is not nul[0].this]
        if others: continue
        sub = f'{l.sql(dialect="sqlite")} NOT IN (SELECT {r.name} FROM {bt.name})'
        b = a.copy(); b.set('joins', [x for x in js if x is not j] or None)
        cond = ' AND '.join([sub] + [c.sql(dialect='sqlite') for c in rest])
        b.set('where', None)
        try: return sqlglot.parse_one(b.sql(dialect='sqlite') + ' WHERE ' + cond, read='sqlite').sql(dialect='sqlite') if ' GROUP BY ' not in b.sql().upper() and ' ORDER BY ' not in b.sql().upper() else None
        except Exception: return None
    return None


T = S.set_ctx(A); W = [S.select(t, prune=False, use_route=False) for t in T]
hits = [(i, W[i]['sql'], lj2notin(W[i]['sql'])) for i in range(len(T)) if re.search(r'(?is)left\s+join.*is\s+null', W[i]['sql'] or '')]
rw = [(i, s, r) for i, s, r in hits if r]
if sp == 'train':
    import tsjudge as TJ
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(8) as ex: J = dict((a[0], bool(v[1])) for a, v in zip(rw, ex.map(TJ.judge, [(r, T[i]['gold'], T[i]['db']) for i, s, r in rw])))
else:
    L = labels(f'{DSN} dev', {(r, T[i]['gold'], T[i]['db']) for i, s, r in rw}); J = {i: L.get((r, T[i]['gold'], T[i]['db']), False) for i, s, r in rw}
b0 = sum(W[i]['ok'] for i, s, r in hits); fix = sum(J[i] and not W[i]['ok'] for i, s, r in rw); brk = sum(W[i]['ok'] and not J[i] for i, s, r in rw)
print(f'######## {ds} {sp}:胜者含 LEFT JOIN…IS NULL {len(hits)} 轮(对 {b0}),可改写 {len(rw)};改写后 错→对 {fix} / 对→错 {brk}', flush=True)
for i, s, r in rw[:4]: print(f'   {s}\n → {r}\n   gold {T[i]["gold"]}', flush=True)
