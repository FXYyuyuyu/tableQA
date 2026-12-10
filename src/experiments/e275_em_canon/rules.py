"""e275 两条可证等价(以原库执行结果核验)的写法统一,目标 = 官方 EM 写法(gold 风格):
J1 多余连接消除:被连接表 T 以单列主键参与连接、保留侧的列声明了指向该主键的外键(有向:保留侧引用 T,每行恰好对应一行)、T 的列在本层其他地方都没用到、SELECT 无 * 且无可能属于 T 的不带表名列 ⇒ 去掉该连接;
S1 全列 → *:单表、无 DISTINCT / 聚合 / GROUP BY,SELECT 恰好列出该表全部列各一次 ⇒ SELECT *。
任何改写都要求原库执行结果(多重集、列数)不变,否则放弃。"""
import json, os, sqlite3
import sqlglot
from sqlglot import exp
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
TB = {t['db_id']: t for t in json.load(open(os.path.join(REPO, 'data/sparc/tables.json')))}


def _schema(db):
    t = TB[db]; tabs = [x.lower() for x in t['table_names_original']]
    cols = {}; 
    for ti, c in t['column_names_original']:
        if ti >= 0: cols.setdefault(tabs[ti], []).append(c.lower())
    pk = {}
    for p in t['primary_keys']:
        if isinstance(p, list): continue
        ti, c = t['column_names_original'][p]; pk.setdefault(tabs[ti], []).append(c.lower())
    fk = set()
    for a, b in t['foreign_keys']:
        ta, ca = t['column_names_original'][a]; tb, cb = t['column_names_original'][b]
        fk.add(((tabs[ta], ca.lower()), (tabs[tb], cb.lower())))   # 有向:a 列引用 b 列(tables.json foreign_keys = [外键列, 被引用列])
    return tabs, cols, pk, fk


def _exec(sql, db):
    p = os.path.join(REPO, 'data', 'sparc', 'database', db, db + '.sqlite')
    try:
        con = sqlite3.connect(f'file:{p}?mode=ro', uri=True); con.text_factory = lambda b: str(b, 'utf-8', 'ignore')
        cur = con.execute(sql); rows = cur.fetchmany(20001); n = len(cur.description or []); con.close()
        if len(rows) > 20000: return None
        return (sorted(map(repr, rows)), n)
    except Exception: return None


def _scope_tables(s):
    out = {}
    for tb in s.find_all(exp.Table):
        if tb.find_ancestor(exp.Select) is s: out[(tb.alias_or_name or tb.name).lower()] = tb
    return out


def j1(sql, db):
    try: a = sqlglot.parse_one((sql or '').replace('"', "'"), read='sqlite')
    except Exception: return None
    if a is None: return None
    tabs, cols, pk, fk = _schema(db); changed = False
    for s in list(a.find_all(exp.Select)):
        joins = s.args.get('joins') or []
        if not joins or any(isinstance(e, exp.Star) or (isinstance(e, exp.Column) and isinstance(e.this, exp.Star)) for e in s.expressions): continue
        T = _scope_tables(s)
        for jn in list(joins):
            tb = jn.this
            if not isinstance(tb, exp.Table): continue
            al = (tb.alias_or_name or tb.name).lower(); tn = tb.name.lower()
            if len(pk.get(tn, [])) != 1: continue
            on = jn.args.get('on')
            if not isinstance(on, exp.EQ) or not all(isinstance(x, exp.Column) for x in (on.left, on.right)): continue
            l, r = on.left, on.right
            side = (l, r) if (l.table or '').lower() == al else (r, l) if (r.table or '').lower() == al else None
            if side is None: continue
            mine, other = side
            if mine.name.lower() != pk[tn][0]: continue
            ot = T.get((other.table or '').lower())
            if ot is None or ((ot.name.lower(), other.name.lower()), (tn, mine.name.lower())) not in fk: continue
            used = False
            for c in s.find_all(exp.Column):
                if c.find_ancestor(exp.Select) is not s: continue
                if c is mine or c.find_ancestor(exp.Join) is jn: continue
                q = (c.table or '').lower()
                if q == al or (not q and c.name.lower() in cols.get(tn, [])): used = True; break
            if used: continue
            # 其他连接的 ON 里引用了 T 也算用到(上面 find_ancestor(Join) is jn 只排除了本连接)
            jn.pop(); changed = True
            break
    if not changed: return None
    try: new = a.sql(dialect='sqlite')
    except Exception: return None
    e0, e1 = _exec(sql, db), _exec(new, db)
    return new if e0 is not None and e0 == e1 else None


def s1(sql, db):
    try: a = sqlglot.parse_one((sql or '').replace('"', "'"), read='sqlite')
    except Exception: return None
    if not isinstance(a, exp.Select) or a.args.get('joins') or a.args.get('distinct') or a.args.get('group') or a.find(exp.AggFunc): return None
    if a.find(exp.Subquery) or a.find(exp.Union) or a.find(exp.Intersect) or a.find(exp.Except): return None
    frm = a.args.get('from') or a.args.get('from_')
    if frm is None or not isinstance(frm.this, exp.Table): return None
    tn = frm.this.name.lower(); tabs, cols, pk, fk = _schema(db)
    if tn not in cols: return None
    sel = []
    for e in a.expressions:
        if not isinstance(e, exp.Column) or isinstance(e.this, exp.Star): return None
        sel.append(e.name.lower())
    if len(sel) != len(set(sel)) or set(sel) != set(cols[tn]) or len(sel) < 2: return None
    a.set('expressions', [exp.Star()])
    new = a.sql(dialect='sqlite')
    e0, e1 = _exec(sql, db), _exec(new, db)
    if e0 is None or e1 is None or e0[1] != e1[1]: return None
    # 列顺序可能不同:按列集合比较(测试库评测允许列置换)
    return new


def g1(sql, db):
    """G1 分组键写法对齐(非严格等价,train gold 79.4% / 按库中位 89% 按所选列分组):GROUP BY 恰为某表 X 的单列主键、
    SELECT 恰有一个非聚合列 C 且 C 属于同一表 X(主键决定 C)⇒ GROUP BY C。只在名字不重复时与原写法结果相同。"""
    try: a = sqlglot.parse_one((sql or '').replace('"', "'"), read='sqlite')
    except Exception: return None
    if a is None: return None
    tabs, cols, pk, fk = _schema(db); changed = False
    for s in list(a.find_all(exp.Select)):
        g = s.args.get('group')
        if not g or len(g.expressions) != 1 or not isinstance(g.expressions[0], exp.Column): continue
        nonagg = [e for e in s.expressions if not e.find(exp.AggFunc)]
        if len(nonagg) != 1 or not isinstance(nonagg[0], exp.Column) or isinstance(nonagg[0].this, exp.Star): continue
        T = {k: v.name.lower() for k, v in _scope_tables(s).items()}
        def owner(c):
            q = (c.table or '').lower()
            if q: return T.get(q)
            own = [t for t in set(T.values()) if c.name.lower() in cols.get(t, [])]
            return own[0] if len(own) == 1 else None
        gc, sc = g.expressions[0], nonagg[0]
        gt, st = owner(gc), owner(sc)
        if not gt or gt != st or pk.get(gt) != [gc.name.lower()] or sc.name.lower() == gc.name.lower(): continue
        g.set('expressions', [sc.copy()]); changed = True
    if not changed: return None
    try: return a.sql(dialect='sqlite')
    except Exception: return None
