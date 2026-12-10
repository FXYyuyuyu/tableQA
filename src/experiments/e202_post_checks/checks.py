#!/usr/bin/env python3
"""e202 后置确定性检查(用户第 1、2 点):问句不变式(Q-invariant,AST)+ 执行结果形态(执行层)。零 GPU。
每条检查 = (触发:只看问句) → (违反:只看候选 SQL 的 AST 或执行结果)。
用法:被 j5.py 调用;也可单独 import 用于部署。"""
import re
import sqlglot
from sqlglot import exp

NUM = {'two': 2, 'three': 3, 'four': 4, 'five': 5, 'six': 6, 'seven': 7, 'eight': 8, 'nine': 9, 'ten': 10}
_P = {}


def ast(sql):
    if sql in _P: return _P[sql]
    try: t = sqlglot.parse_one(sql or '', read='sqlite')
    except Exception: t = None
    s = None if t is None else (t if isinstance(t, exp.Select) else t.find(exp.Select))
    _P[sql] = (t, s)
    return t, s


def _sing(w):
    w = w.lower()
    for suf, rep in (('ies', 'y'), ('ses', 's'), ('s', '')):
        if w.endswith(suf) and len(w) > 3: return w[:-len(suf)] + rep
    return w


def sel_tokens(s):
    """SELECT 中非聚合投影涉及的列名 / 表名词元(小写、单数化、按下划线拆)。"""
    toks = set()
    for e in s.expressions:
        if isinstance(e, exp.Star) or (isinstance(e, exp.Column) and isinstance(e.this, exp.Star)):
            toks.add('*'); continue
        if e.find(exp.AggFunc): continue
        for c in e.find_all(exp.Column):
            for part in re.split(r'[_\s]+', c.name.lower()): toks.add(_sing(part))
            if c.table: toks.add(_sing(c.table.lower()))
    return toks


# ---------------------------------------------------------------- 问句不变式
def q_count(q):
    return bool(re.search(r'\bhow many\b|\bcount\b', q))


def q_each(q):
    return bool(re.search(r'\bfor each\b|\bfor every\b|\bper\b|\beach\b', q)) and \
        bool(re.search(r'\bhow many\b|\bnumber of\b|\bcount\b|\baverage\b|\btotal\b|\bsum\b|\bmax|\bmin', q))


def q_order(q):
    return bool(re.search(r'\bsort|\bsorted\b|\border(ed)? (by|them|the|it|in)\b|\bascending\b|\bdescending\b|\balphabetical', q))


def q_topk(q):
    m = re.search(r'\btop (\d+|' + '|'.join(NUM) + r')\b|\b(\d+|' + '|'.join(NUM) + r') (highest|lowest|largest|smallest|most|least|oldest|youngest|best|biggest)', q)
    if not m: return None
    v = m.group(1) or m.group(2); return int(v) if v.isdigit() else NUM[v]


def q_entity(q):
    """'which / what <名词>' 的中心名词(去冠词),只在名词后接动词 / 介词时取(避免 'what is …')。"""
    m = re.match(r'\s*(?:which|what)\s+(?:of the\s+|of these\s+|of them\s+)?([a-z]+)\b', q)
    if not m: return None
    w = m.group(1)
    if w in {'is', 'are', 'was', 'were', 'do', 'does', 'did', 'about', 'if', 'of', 'the', 'one', 'ones', 'kind', 'type', 'about'}: return None
    return _sing(w)


def violations(q, sql):
    """返回该 SQL 违反的问句不变式列表(只对问句触发的规则检查)。"""
    q = ' ' + re.sub(r'\s+', ' ', (q or '').lower()) + ' '
    t, s = ast(sql)
    if s is None: return ['无法解析']
    v = []
    if q_count(q) and not any(e.find(exp.Count) or e.find(exp.Sum) for e in s.expressions): v.append('count')
    if q_each(q) and not s.args.get('group'): v.append('each')
    if q_order(q) and not s.args.get('order'): v.append('order')
    k = q_topk(q)
    if k is not None:
        lim = s.args.get('limit')
        try: lv = int(lim.expression.sql()) if lim is not None else None
        except Exception: lv = -1
        if lv != k: v.append('topk')
    w = q_entity(q.strip())
    if w:
        toks = sel_tokens(s)
        if '*' not in toks and w not in toks and not any(w in x or x in w for x in toks if len(x) > 3): v.append('entity')
    return v


# ---------------------------------------------------------------- 执行结果形态
def _is_num(x):
    if isinstance(x, (int, float)): return True
    try: float(str(x)); return True
    except Exception: return False


def shape_violations(q, rows):
    """rows = 执行结果(元组列表)或 None(执行错)。"""
    q = ' ' + re.sub(r'\s+', ' ', (q or '').lower()) + ' '
    if rows is None: return ['执行错']
    v = []
    if not rows: v.append('空')
    if rows and re.search(r'\bnames?\b', q) and all(all(_is_num(x) for x in r) for r in rows[:20]): v.append('问名字全是数字')
    if rows and re.search(r'\bhow many\b', q) and not q_each(q) and not re.search(r'\beach\b|\bper\b|\bfor every\b', q) and len(rows) > 1:
        v.append('问数量返回多行')
    return v
