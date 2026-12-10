"""e201 状态编译式程式的确定性编译器:对话状态(JSON)→ SQLite SQL。模型只维护状态,SQL 写法由这里保证。

状态格式:
{"select": ["table.col" | "*" | "table.*" | "COUNT(*)" | "AVG(table.col)" ...],
 "distinct": false,
 "where": [cond, ...]                       # 合取;cond 见下
 "group_by": ["table.col", ...],
 "having": [{"expr": "COUNT(*)", "op": ">", "value": 1}, ...],
 "order_by": [{"expr": "table.col" | "COUNT(*)" ..., "dir": "ASC" | "DESC"}, ...],
 "limit": 3,
 "tables": ["table", ...],                  # 可选:额外必须出现的表(列里出现的表自动加入)
 "set_op": {"op": "EXCEPT" | "INTERSECT" | "UNION", "query": state}}
cond = {"col": "table.col", "op": "=", "value": v}                       # op ∈ = != > < >= <= LIKE NOT LIKE
     | {"col": "table.col", "op": "IN" | "NOT IN", "value": [v, ...] | {"query": state}}
     | {"col": "table.col", "op": "BETWEEN", "value": [a, b]}
     | {"col": "table.col", "op": "IS NULL" | "IS NOT NULL"}
     | {"col": "table.col", "op": ">", "value": {"query": state}}           # 标量子查询
     | {"or": [cond, ...]}
连接:涉及的表在外键图上按最短路连通(中间表自动加入),ON 用外键列;同表自连接不支持。"""
import json, re
from collections import deque

_SCH = {}
_ID = re.compile(r'([A-Za-z_][A-Za-z0-9_]*)\.([A-Za-z_][A-Za-z0-9_]*|\*)')
_OPS = {'=', '!=', '<>', '>', '<', '>=', '<=', 'LIKE', 'NOT LIKE', 'IN', 'NOT IN', 'BETWEEN', 'IS NULL', 'IS NOT NULL'}


class CompileError(Exception):
    pass


def load_schema(tables_json, db):
    key = (tables_json, db)
    if key in _SCH: return _SCH[key]
    T = {t['db_id']: t for t in json.load(open(tables_json, encoding='utf-8'))}[db]
    tabs = T['table_names_original']
    cols = {}
    for ti, c in T['column_names_original']:
        if ti >= 0: cols.setdefault(tabs[ti].lower(), {})[c.lower()] = c
    g = {t.lower(): [] for t in tabs}
    for a, b in T['foreign_keys']:
        ta, ca = T['column_names_original'][a]; tb, cb = T['column_names_original'][b]
        A, B = tabs[ta].lower(), tabs[tb].lower()
        if A == B: continue
        g[A].append((B, ca, cb)); g[B].append((A, cb, ca))
    _SCH[key] = dict(tabs={t.lower(): t for t in tabs}, cols=cols, g=g)
    return _SCH[key]


def _ref_tables(s, sch):
    out = []
    for t, c in _ID.findall(s or ''):
        tl = t.lower()
        if tl not in sch['tabs']: raise CompileError(f'unknown table {t}')
        if c != '*' and c.lower() not in sch['cols'][tl]: raise CompileError(f'unknown column {t}.{c}')
        out.append(tl)
    return out


_KW = {'count', 'sum', 'avg', 'max', 'min', 'distinct', 'as', 'and', 'or', 'not', 'null', 'asc', 'desc', 'cast', 'real', 'integer',
       'text', 'length', 'lower', 'upper', 'abs', 'round', 'case', 'when', 'then', 'else', 'end', 'like', 'in', 'is', 'between'}


def _qualify_bare(s, sch, tabs):
    """e201 v2:不带表名的列名 → 在已涉及的表中唯一解析(否则在全库中唯一解析)并补表名;无法唯一解析则报错。"""
    out = []; i = 0
    for m in re.finditer(r"'[^']*'|\"[^\"]*\"|([A-Za-z_][A-Za-z0-9_]*)(\s*\()?", s):
        out.append(s[i:m.start()]); i = m.end(); tok = m.group(1)
        if tok is None or m.group(2) or tok.lower() in _KW or (m.start() > 0 and s[m.start() - 1] == '.') \
                or (m.end() < len(s) and s[m.end()] == '.'):
            out.append(m.group(0)); continue
        own = [t for t in dict.fromkeys(tabs) if tok.lower() in sch['cols'][t]]
        cand = own or [t for t in sch['cols'] if tok.lower() in sch['cols'][t]]
        if len(cand) != 1:
            if not cand: raise CompileError(f'unknown column {tok}')
            raise CompileError(f'ambiguous column {tok}: write table.column ({", ".join(sch["tabs"][t] for t in cand[:4])})')
        tabs.append(cand[0]); out.append(f'{cand[0]}.{tok}')
    out.append(s[i:])
    return ''.join(out)


def _canon_expr(s, sch, tabs=None):
    """table.col 统一成库内原始大小写;v2:不带表名的列名先补表名;其余原样(聚合函数等)。"""
    if tabs is not None: s = _qualify_bare(s, sch, tabs)
    def rep(m):
        tl = m.group(1).lower(); c = m.group(2)
        return f'{sch["tabs"][tl]}.{c if c == "*" else sch["cols"][tl][c.lower()]}'
    return _ID.sub(rep, s)


def _lit(v):
    if isinstance(v, bool): return '1' if v else '0'
    if isinstance(v, (int, float)): return repr(v)
    if v is None: return 'NULL'
    return "'" + str(v).replace("'", "''") + "'"


def _join(tables, sch):
    tables = list(dict.fromkeys(tables))
    if not tables: raise CompileError('no table')
    root = tables[0]; used = {root}; edges = []
    for t in tables[1:]:
        if t in used: continue
        prev = {x: None for x in used}; dq = deque(used); found = None
        while dq:
            u = dq.popleft()
            if u == t: found = u; break
            for v, cu, cv in sch['g'][u]:
                if v not in prev: prev[v] = (u, cu, cv); dq.append(v)
        if found is None: raise CompileError(f'no join path to {t}')
        path = []; x = t
        while prev[x] is not None:
            u, cu, cv = prev[x]; path.append((u, x, cu, cv)); x = u
        for u, v, cu, cv in reversed(path):
            if v not in used: edges.append((u, v, cu, cv)); used.add(v)
    sql = sch['tabs'][root]
    for u, v, cu, cv in edges:
        sql += f' JOIN {sch["tabs"][v]} ON {sch["tabs"][u]}.{cu} = {sch["tabs"][v]}.{cv}'
    return sql


def _cond(c, sch, tabs):
    if 'or' in c:
        return '(' + ' OR '.join(_cond(x, sch, tabs) for x in c['or']) + ')'
    col = c.get('col', ''); op = str(c.get('op', '=')).upper().strip()
    if op not in _OPS: raise CompileError(f'bad op {op}')
    tabs += _ref_tables(col, sch); col = _canon_expr(col, sch, tabs)
    v = c.get('value')
    if op in ('IS NULL', 'IS NOT NULL'): return f'{col} {op}'
    if isinstance(v, dict) and 'query' in v:
        return f'{col} {op} ({compile_state(v["query"], sch)})'
    if op in ('IN', 'NOT IN'):
        vs = v if isinstance(v, list) else [v]
        return f'{col} {op} (' + ', '.join(_lit(x) for x in vs) + ')'
    if op == 'BETWEEN':
        if not isinstance(v, list) or len(v) != 2: raise CompileError('BETWEEN needs two values')
        return f'{col} BETWEEN {_lit(v[0])} AND {_lit(v[1])}'
    return f'{col} {op} {_lit(v)}'


def compile_state(st, sch):
    if not isinstance(st, dict): raise CompileError('state is not an object')
    sel = st.get('select') or ['*']
    tabs = [t.lower() for t in st.get('tables', []) if t.lower() in sch['tabs']]
    for x in sel: tabs += _ref_tables(x, sch)
    where = [_cond(c, sch, tabs) for c in st.get('where', [])]
    grp = st.get('group_by', []) or []
    for x in grp: tabs += _ref_tables(x, sch)
    hav = []
    for h in st.get('having', []) or []:
        e = h.get('expr', 'COUNT(*)'); tabs += _ref_tables(e, sch); e = _canon_expr(e, sch, tabs)
        v = h.get('value')
        hav.append(f'{e} {str(h.get("op", ">")).upper()} ' +
                   (f'({compile_state(v["query"], sch)})' if isinstance(v, dict) and 'query' in v else _lit(v)))
    order = []
    for o in st.get('order_by', []) or []:
        e = o.get('expr', ''); tabs += _ref_tables(e, sch); e = _canon_expr(e, sch, tabs)
        order.append(f'{e} {"DESC" if str(o.get("dir", "ASC")).upper() == "DESC" else "ASC"}')
    sel = [x if x.strip() == '*' else _canon_expr(x, sch, tabs) for x in sel]
    grp = [_canon_expr(x, sch, tabs) for x in grp]
    if not tabs: raise CompileError('no table referenced')
    sql = 'SELECT ' + ('DISTINCT ' if st.get('distinct') else '') + ', '.join(sel)
    sql += ' FROM ' + _join(tabs, sch)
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
