#!/usr/bin/env python3
"""e248 共用:SQL 成分抽取与相邻两轮 SQL 的 AST 差分(确定性操作判定)。
成分:表集合、SELECT 项(去表限定)、聚合、WHERE 顶层合取项、GROUP BY、HAVING、ORDER BY/LIMIT、顶层集合运算、子查询数。
差分标签(可多个):SCRATCH(表集合不相交)、W+(只加条件)/W-(只删条件)/W~(条件替换)、S(投影)、A(聚合)、G(分组/HAVING)、
O(排序/LIMIT)、SET(新增集合运算或 NOT IN/EXCEPT 子查询)、J(连表变化)、N(子查询增加)、SAME(无差别)。
映射到六行程式的 7 类:SCRATCH > SET > AGGREGATE(A/G)> SORT(O)> REFINE(W*)> PROJECT(S/J/N/SAME)。"""
import re
import sqlglot
from sqlglot import exp

ORDER7 = ['SCRATCH', 'SET', 'AGGREGATE', 'SORT', 'REFINE', 'PROJECT']
MAP = {'SCRATCH': 'SCRATCH', 'SET': 'SET', 'A': 'AGGREGATE', 'G': 'AGGREGATE', 'O': 'SORT', 'W+': 'REFINE', 'W-': 'REFINE', 'W~': 'REFINE',
       'S': 'PROJECT', 'J': 'PROJECT', 'N': 'PROJECT', 'SAME': 'PROJECT'}


def _norm(e):
    e = e.copy()
    for c in e.find_all(exp.Column):
        c.set('table', None)
    for l in e.find_all(exp.Literal):
        if l.is_string: l.set('this', l.this.lower())
    return e.sql(dialect='sqlite').lower()


def _conj(w):
    out, st = [], [w]
    while st:
        n = st.pop()
        if isinstance(n, exp.And): st += [n.left, n.right]
        elif isinstance(n, exp.Paren) and isinstance(n.this, exp.And): st.append(n.this)
        else: out.append(n)
    return out


def comp(sql):
    try: t = sqlglot.parse_one((sql or '').replace('"', "'"), read='sqlite')
    except Exception: return None
    if t is None: return None
    setop = ''
    top = t
    if isinstance(t, (exp.Union, exp.Intersect, exp.Except)):
        setop = type(t).__name__.lower(); top = t.left if isinstance(t.left, exp.Select) else next(t.find_all(exp.Select), None)
    if not isinstance(top, exp.Select): return None
    tabs = {tb.name.lower() for tb in t.find_all(exp.Table)}
    sel = tuple(_norm(e.this if isinstance(e, exp.Alias) else e) for e in top.expressions)
    aggs = tuple(sorted(type(a).__name__.lower() for e in top.expressions for a in e.find_all(exp.AggFunc)))
    w = top.args.get('where')
    where = frozenset(_norm(c) for c in _conj(w.this)) if w else frozenset()
    notin = any(isinstance(c, exp.Not) and c.find(exp.In) and c.find(exp.Select) for c in (_conj(w.this) if w else []))
    g = top.args.get('group'); grp = frozenset(_norm(x) for x in g.expressions) if g else frozenset()
    h = top.args.get('having'); hav = _norm(h.this) if h else ''
    o = top.args.get('order'); order = tuple(_norm(x) for x in o.expressions) if o else ()
    lim = top.args.get('limit'); lim = _norm(lim) if lim else ''
    nsub = sum(1 for _ in t.find_all(exp.Subquery)) + sum(1 for s in t.find_all(exp.Select) if s is not top and not s.find_ancestor(exp.Subquery)) - (1 if setop else 0)
    return dict(tabs=tabs, sel=sel, aggs=aggs, where=where, notin=notin, grp=grp, hav=hav, order=order, lim=lim, setop=setop, nsub=max(nsub, 0))


def diff(p, c):
    """p, c = comp(上一轮), comp(本轮);返回差分标签集合。"""
    if p is None or c is None: return None
    if not (p['tabs'] & c['tabs']): return {'SCRATCH'}
    L = set()
    add, rem = c['where'] - p['where'], p['where'] - c['where']
    if add and not rem: L.add('W+')
    elif rem and not add: L.add('W-')
    elif add and rem: L.add('W~')
    if (c['setop'] and c['setop'] != p['setop']) or (c['notin'] and not p['notin']): L.add('SET')
    if tuple(s for s in c['sel']) != tuple(s for s in p['sel']):
        if c['aggs'] != p['aggs']: L.add('A')
        else: L.add('S')
    if c['grp'] != p['grp'] or c['hav'] != p['hav']: L.add('G')
    if c['order'] != p['order'] or c['lim'] != p['lim']: L.add('O')
    if c['tabs'] != p['tabs']: L.add('J')
    if c['nsub'] > p['nsub'] and 'SET' not in L: L.add('N')
    return L or {'SAME'}


def op7(labels):
    """差分标签 → 7 类中的主类(按优先级)与全部可接受类集合。"""
    if labels is None: return None, set()
    acc = {MAP[l] for l in labels}
    for k in ORDER7:
        if k in acc: return k, acc
    return 'PROJECT', acc


# —— 用户思路 2 的问句规则分流(英文线索)——
CUE = {
    'SET': re.compile(r"\b(except|excluding|exclude|other than|besides|not include|don'?t|do not|does not|doesn'?t|did not|didn'?t|never|without|no longer|not)\b", re.I),
    'SORT': re.compile(r'\b(most|least|top|rank|ranked|ranking|order|ordered|sort|sorted|highest|lowest|largest|smallest|greatest|fewest|biggest|first|last|ascending|descending|alphabetical)\b', re.I),
    'AGGREGATE': re.compile(r'\b(each|per|respectively|average|avg|total|sum|how many|count|number of|maximum|minimum|max|min|mean)\b', re.I),
    'REFINE': re.compile(r'\b(only|just|exclude|also|additionally|what about|how about|those|these|them|they|which of|among|of them|with|whose|that have|who have|that are|who are)\b', re.I),
}
WH = re.compile(r'^\s*(what|which|who|whom|whose|how|where|when|show|list|find|give|tell|count|return|display|get)\b', re.I)
STOP = set('the a an of in on for to and or is are was were be by with what which who how many much show list find give me tell all their its it this that these those them they do does did please can you could i we also only just about there have has had from at as than more less most least each per'.split())


def content(q): return {w for w in re.findall(r'[a-z]+', q.lower()) if w not in STOP and len(w) > 2}


def cue_op(q, prev_q):
    """规则判定(优先级 SET > SORT > AGGREGATE > REFINE;无线索且疑问词开头、与上一轮问句无实词重叠 → SCRATCH;否则 None = 规则不覆盖)。"""
    for k in ('SET', 'SORT', 'AGGREGATE', 'REFINE'):
        if CUE[k].search(q): return k
    if WH.search(q) and not (content(q) & content(prev_q)): return 'SCRATCH'
    return None


def model_op(resp):
    m = re.search(r'(?im)^\s*OPERATION\s*:\s*([A-Z]+)', re.sub(r'(?s)^.*</think>', '', resp or ''))
    return m.group(1).upper() if m else None
