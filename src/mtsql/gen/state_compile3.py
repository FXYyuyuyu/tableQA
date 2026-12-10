"""e206 状态编译 v3 编译器(用户第 2 点):连接路径由模型在状态里显式给出;支持表别名与自连接;缺外键时按同名主键列补边(仅兜底推断用)。

在 v2 状态格式上新增:
  "from":  [{"table": "employees", "as": "e"}, {"table": "employees", "as": "m"}, ...]   # 多表时必须给;同表多次出现须用不同别名
  "joins": [{"left": "e.manager_id", "right": "m.employee_id"}, ...]                    # 多表时必须给;每个非首表至少一条连到已出现的表
列写作 "别名.列" 或 "表.列"(表在 from 中只出现一次时)。没给 from / joins 时退回 v2 行为(外键最短路 + 同名主键补边)。"""
import json, re
from collections import deque
from mtsql.gen.state_compile import CompileError, _lit, _OPS, _KW

_SCH = {}
_ID = re.compile(r'([A-Za-z_][A-Za-z0-9_]*)\.([A-Za-z_][A-Za-z0-9_]*|\*)')


def load_schema(tables_json, db):
    key = (tables_json, db)
    if key in _SCH: return _SCH[key]
    T = {t['db_id']: t for t in json.load(open(tables_json, encoding='utf-8'))}[db]
    tabs = T['table_names_original']; CN = T['column_names_original']
    cols = {}
    for ti, c in CN:
        if ti >= 0: cols.setdefault(tabs[ti].lower(), {})[c.lower()] = c
    g = {t.lower(): [] for t in tabs}
    for a, b in T['foreign_keys']:
        (ta, ca), (tb, cb) = CN[a], CN[b]
        A, B = tabs[ta].lower(), tabs[tb].lower()
        if A != B: g[A].append((B, ca, cb)); g[B].append((A, cb, ca))
    pk = {tabs[CN[i][0]].lower(): CN[i][1].lower() for i in (T['primary_keys'] if isinstance(T['primary_keys'], list) else [])
          if isinstance(i, int)}
    for A in g:                                             # 缺外键兜底:同名列且在一侧是主键
        for B in g:
            if A >= B or any(x[0] == B for x in g[A]): continue
            for c in set(cols[A]) & set(cols[B]):
                if pk.get(A) == c or pk.get(B) == c:
                    g[A].append((B, cols[A][c], cols[B][c])); g[B].append((A, cols[B][c], cols[A][c])); break
    _SCH[key] = dict(tabs={t.lower(): t for t in tabs}, cols=cols, g=g)
    return _SCH[key]


class Ctx:
    def __init__(self, st, sch):
        self.sch = sch; self.alias = {}; self.order = []
        for f in st.get('from', []) or []:
            t = str(f.get('table', '')).lower(); a = str(f.get('as', '') or f.get('table', '')).lower()
            if t not in sch['tabs']: raise CompileError(f'unknown table {f.get("table")}')
            if a in self.alias and self.alias[a] != t: raise CompileError(f'alias {a} used twice')
            if a not in self.alias: self.alias[a] = t; self.order.append(a)
        self.explicit = bool(self.order)

    def ref(self, q):
        q = q.lower()
        if q in self.alias: return q
        if q in self.sch['tabs']:
            ams = [a for a, t in self.alias.items() if t == q]
            if len(ams) > 1: raise CompileError(f'table {q} appears twice in from; use its alias')
            if ams: return ams[0]
            if self.explicit: raise CompileError(f'table {q} is not listed in from')
            self.alias[q] = q; self.order.append(q); return q
        raise CompileError(f'unknown table or alias {q}')

    def col(self, a, c):
        t = self.alias[a]
        if c == '*': return f'{self.disp(a)}.*'
        if c.lower() not in self.sch['cols'][t]: raise CompileError(f'unknown column {t}.{c}')
        return f'{self.disp(a)}.{self.sch["cols"][t][c.lower()]}'

    def disp(self, a):
        t = self.alias[a]
        return self.sch['tabs'][t] if a == t else a

    def expr(self, s):
        out = []; i = 0
        for m in re.finditer(r"'[^']*'|\"[^\"]*\"|([A-Za-z_][A-Za-z0-9_]*)\.([A-Za-z_][A-Za-z0-9_]*|\*)|([A-Za-z_][A-Za-z0-9_]*)(\s*\()?", s or ''):
            out.append(s[i:m.start()]); i = m.end()
            if m.group(1):
                out.append(self.col(self.ref(m.group(1)), m.group(2))); continue
            tok = m.group(3)
            if tok is None or m.group(4) or tok.lower() in _KW:
                out.append(m.group(0)); continue
            own = [a for a in self.order if tok.lower() in self.sch['cols'][self.alias[a]]]
            if len(own) == 1: out.append(self.col(own[0], tok)); continue
            if len(own) > 1: raise CompileError(f'ambiguous column {tok}: write alias.column')
            cand = [t for t in self.sch['cols'] if tok.lower() in self.sch['cols'][t]]
            if len(cand) != 1 or self.explicit: raise CompileError(f'unknown or ambiguous column {tok}')
            out.append(self.col(self.ref(cand[0]), tok))
        out.append((s or '')[i:])
        return ''.join(out)


def _from_clause(ctx, joins):
    sch = ctx.sch
    if not ctx.order: raise CompileError('no table referenced')
    if ctx.explicit and len(ctx.order) > 1:
        conds = []
        for j in joins or []:
            l, r = j.get('left', ''), j.get('right', '')
            ml, mr = _ID.fullmatch(l.strip()), _ID.fullmatch(r.strip())
            if not ml or not mr: raise CompileError(f'join must be alias.column = alias.column: {l} / {r}')
            conds.append((ctx.ref(ml.group(1)), ml.group(2), ctx.ref(mr.group(1)), mr.group(2)))
        placed = [ctx.order[0]]; sql = f'{ctx.sch["tabs"][ctx.alias[placed[0]]]}' + ('' if placed[0] == ctx.alias[placed[0]] else f' AS {placed[0]}')
        rest = ctx.order[1:]; used = set()
        while rest:
            prog = False
            for a in list(rest):
                on = [(i, c) for i, c in enumerate(conds) if i not in used and ((c[0] == a and c[2] in placed) or (c[2] == a and c[0] in placed))]
                if not on: continue
                for i, _ in on: used.add(i)
                tn = ctx.sch['tabs'][ctx.alias[a]]
                sql += f' JOIN {tn}' + ('' if a == ctx.alias[a] else f' AS {a}') + ' ON ' + \
                       ' AND '.join(f'{ctx.col(c[0], c[1])} = {ctx.col(c[2], c[3])}' for _, c in on)
                placed.append(a); rest.remove(a); prog = True
            if not prog: raise CompileError(f'no join condition connects {", ".join(rest)} to {", ".join(placed)}; add it to joins')
        return sql
    if ctx.explicit and len(ctx.order) == 1:              # 单表带别名(修 bug:原先漏写 AS 别名)
        a = ctx.order[0]
        return ctx.sch['tabs'][ctx.alias[a]] + ('' if a == ctx.alias[a] else f' AS {a}')
    # 兜底:外键(含同名主键补边)最短路
    tabs = [ctx.alias[a] for a in ctx.order]
    root = tabs[0]; used = {root}; edges = []
    for t in tabs[1:]:
        if t in used: continue
        prev = {x: None for x in used}; dq = deque(used); found = False
        while dq:
            u = dq.popleft()
            if u == t: found = True; break
            for v, cu, cv in sch['g'][u]:
                if v not in prev: prev[v] = (u, cu, cv); dq.append(v)
        if not found: raise CompileError(f'no join path to {t}; list tables in from and give joins')
        path = []; x = t
        while prev[x] is not None:
            u, cu, cv = prev[x]; path.append((u, x, cu, cv)); x = u
        for u, v, cu, cv in reversed(path):
            if v not in used: edges.append((u, v, cu, cv)); used.add(v)
    sql = sch['tabs'][root]
    for u, v, cu, cv in edges: sql += f' JOIN {sch["tabs"][v]} ON {sch["tabs"][u]}.{cu} = {sch["tabs"][v]}.{cv}'
    return sql


def _cond(c, ctx):
    if 'or' in c: return '(' + ' OR '.join(_cond(x, ctx) for x in c['or']) + ')'
    op = str(c.get('op', '=')).upper().strip()
    if op not in _OPS: raise CompileError(f'bad op {op}')
    col = ctx.expr(c.get('col', '')); v = c.get('value')
    if op in ('IS NULL', 'IS NOT NULL'): return f'{col} {op}'
    if isinstance(v, dict) and 'query' in v: return f'{col} {op} ({compile_state(v["query"], ctx.sch)})'
    if op in ('IN', 'NOT IN'): return f'{col} {op} (' + ', '.join(_lit(x) for x in (v if isinstance(v, list) else [v])) + ')'
    if op == 'BETWEEN':
        if not isinstance(v, list) or len(v) != 2: raise CompileError('BETWEEN needs two values')
        return f'{col} BETWEEN {_lit(v[0])} AND {_lit(v[1])}'
    return f'{col} {op} {_lit(v)}'


def compile_state(st, sch):
    if not isinstance(st, dict): raise CompileError('state is not an object')
    ctx = Ctx(st, sch)
    for t in st.get('tables', []) or []:
        if str(t).lower() in sch['tabs'] and not ctx.explicit: ctx.ref(str(t))
    sel = [x if str(x).strip() == '*' else ctx.expr(str(x)) for x in (st.get('select') or ['*'])]
    where = [_cond(c, ctx) for c in st.get('where', []) or []]
    grp = [ctx.expr(str(x)) for x in st.get('group_by', []) or []]
    hav = []
    for h in st.get('having', []) or []:
        v = h.get('value')
        hav.append(f'{ctx.expr(h.get("expr", "COUNT(*)"))} {str(h.get("op", ">")).upper()} ' +
                   (f'({compile_state(v["query"], sch)})' if isinstance(v, dict) and 'query' in v else _lit(v)))
    order = [f'{ctx.expr(o.get("expr", ""))} {"DESC" if str(o.get("dir", "ASC")).upper() == "DESC" else "ASC"}' for o in st.get('order_by', []) or []]
    sql = 'SELECT ' + ('DISTINCT ' if st.get('distinct') else '') + ', '.join(sel) + ' FROM ' + _from_clause(ctx, st.get('joins'))
    if where: sql += ' WHERE ' + ' AND '.join(where)
    if grp: sql += ' GROUP BY ' + ', '.join(grp)
    if hav: sql += ' HAVING ' + ' AND '.join(hav)
    if order: sql += ' ORDER BY ' + ', '.join(order)
    if st.get('limit') not in (None, '', 0): sql += f' LIMIT {int(st["limit"])}'
    so = st.get('set_op')
    if so and isinstance(so, dict) and so.get('query'):
        op = str(so.get('op', '')).upper()
        if op not in ('EXCEPT', 'INTERSECT', 'UNION'): raise CompileError(f'bad set op {op}')
        sql += f' {op} ' + compile_state(so['query'], sch)
    return sql
