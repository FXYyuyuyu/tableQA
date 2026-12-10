#!/usr/bin/env python3
"""e116 行范围探针:把一条 SQL 改写成"它圈定了哪些行",用于比较候选与上一轮已提交 SQL 的行范围。

动机(e113 §6):失败轮"胜出过宽"11 例中 6 例是丢掉前轮已确立的约束,而现有继承证据按 WHERE 原子文本比对,
漏掉 JOIN(309-1)、HAVING(330-2)、子查询(191-2)形式的继承。探针不看约束写成什么形式,只看它圈出的行。

探针定义(anchor = 两侧共有的表,优先上一轮投影所在的表):
  有 GROUP BY → SELECT <分组键> FROM <原 FROM/JOIN> WHERE <原 WHERE> GROUP BY … HAVING …
  否则        → SELECT DISTINCT <anchor 主键> FROM <原 FROM/JOIN> WHERE <原 WHERE>
集合运算(UNION/EXCEPT/INTERSECT)保留原结构,逐分支改写后按同样的集合运算拼接。
"""
import os, sys
from collections import defaultdict
E112 = '/data/fxy/workspace/text2sql-multiturn-GPT/src/experiments/e112_single_decision'
E113 = '/data/fxy/workspace/text2sql-multiturn-GPT/src/experiments/e113_divergence_coverage'
sys.path.insert(0, E112); sys.path.insert(0, E113)
import ev as E
import dc as DC
from sqlglot import exp


def _tables(sel):
    """该 SELECT 的 FROM/JOIN 表实例:[(别名, 表名)]"""
    _, direct = E.scope_of(sel)
    return direct


def _pk_cols(db, tab):
    pk = sorted(E.SCH[db]['pk'].get(tab, set()))
    if pk: return pk
    cols = sorted(E.ORD[db].get(tab, []) if hasattr(E, 'ORD') else DC.ORD[db].get(tab, []))
    return cols[:1]


def probe_sql(sql, db, anchor=None):
    """返回 (探针 SQL, 锚表名) 或 (None, None)。投影统一为锚表主键;
    GROUP BY + HAVING 通过 `分组键 IN (SELECT 分组键 … GROUP BY … HAVING …)` 并入 WHERE,保证两侧可比。"""
    a = E.parse(sql, db)
    if a is None: return None, None
    root = a.copy()
    branches = [n for n in root.find_all(exp.Select) if n.find_ancestor(exp.Select) is None]
    if not branches: return None, None
    picked = None
    for sel in branches:
        direct = _tables(sel)
        if not direct: return None, None
        names = [t for _, t in direct]
        tab = anchor if (anchor and anchor in names) else None
        if tab is None:
            prov = DC.provenance(sel.sql(dialect='sqlite'), db) or []
            cand = [p[1] for p in prov if p[0] == 'COL' and p[1] in names]
            tab = cand[0] if cand else names[0]
        picked = picked or tab
        al = next((x for x, t in direct if t == tab), tab)
        gb, hv = sel.args.get('group'), sel.args.get('having')
        if gb is not None:
            keys = list(gb.expressions)
            if len(keys) != 1: return None, None
            gk = keys[0]
            if hv is not None:
                sub = sel.copy()
                sub.set('expressions', [gk.copy()]); sub.set('distinct', None)
                for k in ('order', 'limit', 'offset'): sub.set(k, None)
                cond = exp.In(this=gk.copy(), query=sub.subquery())
                w = sel.args.get('where')
                sel.set('where', exp.Where(this=exp.and_(w.this.copy(), cond) if w is not None else cond))
            sel.set('group', None); sel.set('having', None)
        cols = _pk_cols(db, tab)
        if not cols: return None, None
        sel.set('expressions', [exp.column(c, table=al) for c in cols])
        sel.set('distinct', exp.Distinct())
        for k in ('order', 'limit', 'offset'):
            if sel.args.get(k) is not None: sel.set(k, None)
    return root.sql(dialect='sqlite'), picked


def scope(sql, db, anchor=None):
    """执行探针,返回 (行集合, 锚表) 或 (None, None)。"""
    p, tab = probe_sql(sql, db, anchor)
    if p is None: return None, None
    e = DC.ex(p, db)
    if e is None: return None, None
    return {tuple(map(DC.norm, r)) for r in e[0]}, tab


def relation(a, b):
    if a is None or b is None: return None
    if a == b: return '相同'
    if a < b: return '⊂'
    if a > b: return '⊃'
    return '交叠' if a & b else '不相交'


def compare(cand_sql, prev_sql, db):
    """候选相对上一轮已提交 SQL 的行范围关系;锚表以上一轮为准。返回 (关系, 锚表) 或 (None, None)。"""
    sp, tab = scope(prev_sql, db)
    if sp is None: return None, None
    sc, tab2 = scope(cand_sql, db, anchor=tab)
    if sc is None or tab2 != tab: return None, tab
    return relation(sc, sp), tab
