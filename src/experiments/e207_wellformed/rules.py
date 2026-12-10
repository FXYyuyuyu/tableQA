#!/usr/bin/env python3
"""e207 零参数结构良构性检查(用户第 1 点):只依赖 SQL 语义与 schema(主键 / 外键),不依赖库内容、不从 train 学任何阈值。
F1 分组函数依赖:有 GROUP BY 时,SELECT / ORDER BY 中每个非聚合列必须 ∈ GROUP BY,或其表的主键 ∈ 分组键在 JOIN 等式下的闭包(由主键函数决定)。
F4 无分组聚合排序:无 GROUP BY、ORDER BY 含聚合、SELECT 含非聚合列 → 退化为任意一行。
F5 无分组 HAVING:无 GROUP BY 却有 HAVING 且 SELECT 含非聚合列。
F7 平凡连接:JOIN ON 两边是同一列(同别名同列名)→ 实为笛卡尔积。
只检查最外层与集合运算各分支的 SELECT;子查询内各自独立检查。"""
import json, re
import sqlglot
from sqlglot import exp

_T = None


def schema(db):
    global _T
    if _T is None:
        _T = {t['db_id']: t for t in json.load(open('data/sparc/tables.json', encoding='utf-8'))}
    t = _T[db]; tabs = [x.lower() for x in t['table_names_original']]
    pk = {}
    for i in t['primary_keys']:
        for j in (i if isinstance(i, list) else [i]):
            ti, c = t['column_names_original'][j]; pk.setdefault(tabs[ti], set()).add(c.lower())
    cols = {}
    for ti, c in t['column_names_original']:
        if ti >= 0: cols.setdefault(tabs[ti], set()).add(c.lower())
    return tabs, pk, cols


def _has_agg(e): return e.find(exp.AggFunc) is not None


class Res:
    def __init__(self, s, db):
        tabs, self.pk, self.cols = schema(db)
        self.alias = {}
        for tb in s.find_all(exp.Table):
            if tb.find_ancestor(exp.Select) is not s: continue
            self.alias[(tb.alias_or_name or tb.name).lower()] = tb.name.lower()
        self.tabs = set(self.alias.values())

    def key(self, c):
        """列 → (表, 列名);无表前缀时在本层表中唯一解析,否则 None。"""
        n = c.name.lower()
        if c.table: return (self.alias.get(c.table.lower(), c.table.lower()), n)
        own = [t for t in self.tabs if n in self.cols.get(t, set())]
        return (own[0], n) if len(own) == 1 else None


def _uf_closure(s, R, seeds):
    """分组键在 JOIN / WHERE 等式下的闭包。"""
    eq = []
    for node in list(s.find_all(exp.EQ)):
        if node.find_ancestor(exp.Select) is not s: continue
        l, r = node.left, node.right
        if isinstance(l, exp.Column) and isinstance(r, exp.Column):
            a, b = R.key(l), R.key(r)
            if a and b: eq.append((a, b))
    S = set(seeds); ch = True
    while ch:
        ch = False
        for a, b in eq:
            if a in S and b not in S: S.add(b); ch = True
            if b in S and a not in S: S.add(a); ch = True
    return S


def check_select(s, db):
    out = []
    try: R = Res(s, db)
    except Exception: return out
    grp = s.args.get('group'); sel = s.expressions; order = s.args.get('order')
    nonagg_sel = [e for e in sel if not _has_agg(e) and not isinstance(e, exp.Star) and not (isinstance(e, exp.Column) and isinstance(e.this, exp.Star))
                  and e.find(exp.Column) is not None]
    if grp:
        gk = [R.key(c) for g in grp.expressions for c in g.find_all(exp.Column)]
        if all(gk):
            clo = _uf_closure(s, R, gk)
            for e in nonagg_sel + ([o for o in order.expressions if not _has_agg(o)] if order else []):
                for c in e.find_all(exp.Column):
                    k = R.key(c)
                    if k is None or k in clo: continue
                    t = k[0]
                    if R.pk.get(t) and R.pk[t] <= {kk[1] for kk in clo if kk[0] == t}: continue
                    out.append('F1'); break
                if 'F1' in out: break
    else:
        if order and any(_has_agg(o) for o in order.expressions) and nonagg_sel: out.append('F4')
        if s.args.get('having') and nonagg_sel: out.append('F5')
    for j in s.args.get('joins') or []:
        on = j.args.get('on')
        if on is None: continue
        for node in on.find_all(exp.EQ):
            l, r = node.left, node.right
            if isinstance(l, exp.Column) and isinstance(r, exp.Column) and l.name.lower() == r.name.lower() and \
                    (l.table or '').lower() == (r.table or '').lower():
                out.append('F7')
    return out


def violations(sql, db):
    try: t = sqlglot.parse_one(sql or '', read='sqlite')
    except Exception: return None
    if t is None: return None
    out = []
    for s in t.find_all(exp.Select):
        out += check_select(s, db)
    return sorted(set(out))
