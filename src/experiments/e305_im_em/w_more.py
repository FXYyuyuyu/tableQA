#!/usr/bin/env python3
"""e305 写法改写候选(原库结果不变且官方解析器能解析才改;否则返回 None):
W10 顶层单列最值 SELECT MIN|MAX(x) FROM …(无 GROUP / ORDER / LIMIT)→ SELECT x FROM … ORDER BY x ASC|DESC LIMIT 1
W11 顶层单表 SELECT k FROM t WHERE k NOT IN (子查询)(k 为 t 的单列主键,WHERE 只此一项)→ SELECT k FROM t EXCEPT 子查询
W12 FROM 中派生表的别名未被引用 → 去掉别名(官方解析器不支持派生表别名)"""
import json, os, re, sys
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
sys.path[:0] = [REPO, os.path.join(REPO, 'src'), os.path.join(REPO, 'src/experiments/e149_oracle_anatomy'), os.path.join(REPO, 'src/experiments/e143_em_diagnosis')]
import sqlglot
from sqlglot import exp
TB = {t['db_id']: t for t in json.load(open(os.path.join(REPO, 'data/sparc/tables.json')))}


def _fix_not(q):
    q = re.sub(r'(?i)\s+NULLS\s+(LAST|FIRST)\b', '', q)        # sqlglot 生成 ORDER BY 时会补 NULLS LAST / FIRST;gold 写法没有,官方解析器也不认
    return re.sub(r'(?i)\bNOT\s+([\w\.]+)\s+(IN|LIKE)\b', r'\1 NOT \2', q)


def _pk(db):
    t = TB[db]; tabs = [x.lower() for x in t['table_names_original']]; out = {}
    for p in t['primary_keys']:
        if isinstance(p, int):
            ti, c = t['column_names_original'][p]; out[tabs[ti]] = c.lower()
    return out


def _check(sql, out, db):
    try:
        import normalize as N
        return out if out and out != sql and N.parses(out, db) and N.same_result(sql, out, db) else None
    except Exception: return None


def _parse(sql):
    try: return sqlglot.parse_one((sql or '').replace('"', "'"), read='sqlite')
    except Exception: return None


def w10(sql, db):
    a = _parse(sql)
    if not isinstance(a, exp.Select) or len(a.expressions) != 1 or any(a.args.get(k) for k in ('group', 'order', 'limit', 'having', 'distinct')): return None
    e = a.expressions[0]
    e = e.this if isinstance(e, exp.Alias) else e
    if not isinstance(e, (exp.Min, exp.Max)) or not isinstance(e.this, exp.Column): return None
    col = e.this.copy(); a.set('expressions', [col.copy()])
    a = a.order_by(exp.Ordered(this=col, desc=isinstance(e, exp.Max))).limit(1)
    return _check(sql, _fix_not(a.sql(dialect='sqlite')), db)


def w11(sql, db):
    a = _parse(sql)
    if not isinstance(a, exp.Select) or a.args.get('joins') or any(a.args.get(k) for k in ('group', 'order', 'limit', 'having')) or len(a.expressions) != 1: return None
    w = a.args.get('where')
    if w is None or not isinstance(w.this, exp.Not) or not isinstance(w.this.this, exp.In): return None
    inn = w.this.this; q = inn.args.get('query')
    if q is None: return None
    sub = q.this if isinstance(q, exp.Subquery) else q
    tabs = [t for t in a.find_all(exp.Table) if t.find_ancestor(exp.Select) is a]
    if len(tabs) != 1 or not isinstance(inn.this, exp.Column) or not isinstance(a.expressions[0], exp.Column): return None
    k = _pk(db).get(tabs[0].name.lower())
    if not k or inn.this.name.lower() != k or a.expressions[0].name.lower() != k: return None
    left = exp.Select(expressions=[a.expressions[0].copy()]).from_(tabs[0].copy())
    out = exp.Except(this=left, expression=sub.copy(), distinct=True)
    return _check(sql, _fix_not(out.sql(dialect='sqlite')), db)


def w12(sql, db):
    a = _parse(sql)
    if a is None: return None
    changed = False
    for s in a.find_all(exp.Select):
        fr = s.args.get('from') or s.args.get('from_')      # sqlglot 新版键名为 from_
        if fr is None or not isinstance(fr.this, exp.Subquery) or not fr.this.alias: continue
        al = fr.this.alias.lower()
        if any((c.table or '').lower() == al for c in s.find_all(exp.Column) if c.find_ancestor(exp.Select) is s): continue
        fr.this.set('alias', None); changed = True
    return _check(sql, _fix_not(a.sql(dialect='sqlite')), db) if changed else None


def w13(sql, db):
    """W13(改变并列时的结果,不是等价改写,须看 TS J5):顶层 WHERE 只有一项 x = (SELECT MAX|MIN(x) FROM t)(子查询无 WHERE)
    → 去掉该条件,ORDER BY x DESC|ASC LIMIT 1。只要求官方可解析;原库结果可以因并列而不同。"""
    a = _parse(sql)
    if not isinstance(a, exp.Select) or any(a.args.get(k) for k in ('group', 'order', 'limit', 'having')): return None
    w = a.args.get('where')
    if w is None or not isinstance(w.this, exp.EQ): return None
    l, r = w.this.left, w.this.right
    if isinstance(l, exp.Subquery): l, r = r, l
    if not isinstance(l, exp.Column) or not isinstance(r, exp.Subquery) or not isinstance(r.this, exp.Select): return None
    sub = r.this
    if sub.args.get('where') or sub.args.get('joins') or len(sub.expressions) != 1: return None
    agg = sub.expressions[0]
    if not isinstance(agg, (exp.Max, exp.Min)) or not isinstance(agg.this, exp.Column) or agg.this.name.lower() != l.name.lower(): return None
    a.set('where', None)
    a = a.order_by(exp.Ordered(this=l.copy(), desc=isinstance(agg, exp.Max))).limit(1)
    out = _fix_not(a.sql(dialect='sqlite'))
    try:
        import normalize as N
        return out if N.parses(out, db) else None
    except Exception: return None


def w14(sql, db):
    """W14:COUNT(DISTINCT 列) → COUNT(*)(无外连接、原库结果不变才改;测试库上可能不同,须看 TS J5)。"""
    a = _parse(sql)
    if a is None: return None
    hit = False
    for s in a.find_all(exp.Select):
        if any((j.args.get('side') or '').upper() in ('LEFT', 'RIGHT', 'FULL') for j in (s.args.get('joins') or [])): continue
        for c in s.find_all(exp.Count):
            if c.find_ancestor(exp.Select) is s and isinstance(c.this, exp.Distinct) and len(c.this.expressions) == 1 and isinstance(c.this.expressions[0], exp.Column):
                c.set('this', exp.Star()); hit = True
    return _check(sql, _fix_not(a.sql(dialect='sqlite')), db) if hit else None


def w15(sql, db):
    """W15:WHERE 中 x IN (SELECT t.pk FROM t [WHERE c])(子查询选单表主键,无分组 / LIMIT)→ JOIN t ON x = t.pk,c 并入外层 WHERE。
    主键唯一 ⇒ 连接不产生重复行,结果等价(仍以原库结果不变把关)。"""
    a = _parse(sql)
    if not isinstance(a, exp.Select) or a.args.get('group') or not a.args.get('where'): return None
    PK = _pk(db)
    def conj(e):
        if isinstance(e, exp.And): return conj(e.left) + conj(e.right)
        return [e]
    cs = conj(a.args['where'].this)
    ins = [c for c in cs if isinstance(c, exp.In) and isinstance(c.this, exp.Column) and c.args.get('query') is not None]
    if len(ins) != 1: return None
    inn = ins[0]; q = inn.args['query']; sub = q.this if isinstance(q, exp.Subquery) else q
    if not isinstance(sub, exp.Select) or sub.args.get('joins') or any(sub.args.get(k) for k in ('group', 'limit', 'order', 'having', 'distinct')) or len(sub.expressions) != 1: return None
    ts = [t for t in sub.find_all(exp.Table) if t.find_ancestor(exp.Select) is sub]
    if len(ts) != 1 or not isinstance(sub.expressions[0], exp.Column): return None
    t2 = ts[0].name; k = PK.get(t2.lower())
    if not k or sub.expressions[0].name.lower() != k: return None
    otabs = [t for t in a.find_all(exp.Table) if t.find_ancestor(exp.Select) is a]
    if t2.lower() in {t.name.lower() for t in otabs}: return None
    unq = [c for c in a.find_all(exp.Column) if c.find_ancestor(exp.Select) is a and not c.table]
    if unq:                                                    # 连接后同名列会歧义:外层只有一张表时先补表名,否则放弃
        if len(otabs) != 1: return None
        for c in unq: c.set('table', exp.to_identifier(otabs[0].alias_or_name))
    rest = [c for c in cs if c is not inn]
    w2 = sub.args.get('where')
    if w2 is not None:
        cond = w2.this.copy()
        for col in cond.find_all(exp.Column):
            if not col.table: col.set('table', exp.to_identifier(t2))
        rest.append(cond)
    a.set('joins', (a.args.get('joins') or []) + [exp.Join(this=exp.Table(this=exp.to_identifier(t2)),
                                                          on=exp.EQ(this=inn.this.copy(), expression=exp.column(k, table=t2)))])
    if rest:
        w = rest[0]
        for r in rest[1:]: w = exp.And(this=w, expression=r)
        a.set('where', exp.Where(this=w))
    else:
        a.set('where', None)
    return _check(sql, _fix_not(a.sql(dialect='sqlite')), db)


def w13b(sql, db):
    """W13 扩展:子查询的 WHERE 与外层除最值条件外的 WHERE 相同时,也改为 ORDER BY … LIMIT 1(改变并列结果,看 TS J5)。"""
    a = _parse(sql)
    if not isinstance(a, exp.Select) or any(a.args.get(k) for k in ('group', 'order', 'limit', 'having')) or not a.args.get('where'): return None
    def conj(e):
        if isinstance(e, exp.And): return conj(e.left) + conj(e.right)
        return [e]
    cs = conj(a.args['where'].this)
    eqs = [c for c in cs if isinstance(c, exp.EQ) and any(isinstance(x, exp.Subquery) for x in (c.left, c.right))]
    if len(eqs) != 1 or len(cs) < 2: return None
    e = eqs[0]; l, r = (e.left, e.right) if isinstance(e.right, exp.Subquery) else (e.right, e.left)
    if not isinstance(l, exp.Column) or not isinstance(r.this, exp.Select): return None
    sub = r.this
    if sub.args.get('joins') or len(sub.expressions) != 1 or not isinstance(sub.expressions[0], (exp.Max, exp.Min)) or not sub.args.get('where'): return None
    agg = sub.expressions[0]
    if not isinstance(agg.this, exp.Column) or agg.this.name.lower() != l.name.lower(): return None
    rest = [c for c in cs if c is not e]
    norm = lambda x: re.sub(r'\b\w+\.', '', x.sql(dialect='sqlite').lower())
    if sorted(norm(c) for c in rest) != sorted(norm(c) for c in conj(sub.args['where'].this)): return None
    w = rest[0]
    for c in rest[1:]: w = exp.And(this=w, expression=c)
    a.set('where', exp.Where(this=w))
    a = a.order_by(exp.Ordered(this=l.copy(), desc=isinstance(agg, exp.Max))).limit(1)
    out = _fix_not(a.sql(dialect='sqlite'))
    try:
        import normalize as N
        return out if N.parses(out, db) else None
    except Exception: return None
