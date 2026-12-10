"""e268 取值修复 v2(R2'):在现役 R2(e022 repair_value,部署栈已用)之后作用。
(a) 表感知值域:按 (表, 列) 取值域,别名解析不到时退回同名列并集;
(b) 不在值域的字面值:先找拼写高度相似的库值(difflib ≥0.85,领先第二名 >0.05),没有再走现役 R2(唯一包含匹配 > difflib ≥0.75)
    —— 修正 R2 的 'Anguila' → 'Ila'、'amc hornet sporabout (sw)' → 'amc hornet'(短库值被包含)类误配,保留 'Florida' → 'FL' 类缩写匹配。
(问句对照的截断规则 (c) 在 train / dev 均零开火,已删除。)
所有替换都用库中原样大小写;只动 = / != 两侧的字符串字面值。"""
import difflib, re, sqlite3
import sqlglot
from sqlglot import exp

_DOM = {}


def domains(db_path):
    if db_path in _DOM: return _DOM[db_path]
    con = sqlite3.connect(f'file:{db_path}?mode=ro', uri=True); con.text_factory = lambda b: str(b, 'utf-8', 'ignore')
    D = {}
    for (t,) in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall():
        for c in [r[1] for r in con.execute(f'PRAGMA table_info("{t}")').fetchall()]:
            try: vals = [r[0] for r in con.execute(f'SELECT DISTINCT "{c}" FROM "{t}" LIMIT 5000').fetchall() if isinstance(r[0], str)]
            except Exception: continue
            if vals: D[(t.lower(), c.lower())] = {v.lower().strip(): v for v in vals if v.strip()}   # 键去首尾空白(库值带尾随空格时 gold 写不带空格的值)
    con.close(); _DOM[db_path] = D; return D


def _alias_map(ast):
    m = {}
    for t in ast.find_all(exp.Table):
        m[(t.alias_or_name or '').lower()] = (t.name or '').lower(); m[(t.name or '').lower()] = (t.name or '').lower()
    return m


def _dom_for(col, amap, D):
    name = (col.name or '').lower(); tq = (col.table or '').lower()
    if tq and tq in amap and (amap[tq], name) in D: return D[(amap[tq], name)]
    owners = [D[(t, name)] for t in set(amap.values()) if (t, name) in D]
    if len(owners) == 1: return owners[0]
    if owners:
        u = {}
        for o in owners: u.update(o)
        return u
    return None


def _ratio(a, b): return difflib.SequenceMatcher(None, a, b).ratio()


def _oov_match(lit, dom):
    """优先级:拼写高度相似(difflib ≥0.85 且领先第二名 >0.05)> 现役 R2(唯一包含匹配 > difflib ≥0.75)。"""
    keys = list(dom)
    best = difflib.get_close_matches(lit, keys, n=2, cutoff=0.85)
    if best and (len(best) == 1 or _ratio(lit, best[0]) - _ratio(lit, best[1]) > 0.05): return best[0]
    cont = [v for v in keys if lit in v or v in lit]
    if len(cont) == 1: return cont[0]
    best = difflib.get_close_matches(lit, keys, n=2, cutoff=0.75)
    if best and (len(best) == 1 or _ratio(lit, best[0]) - _ratio(lit, best[1]) > 0.05): return best[0]
    return None


def _spans(q, maxlen=8):
    w = re.findall(r"[\w'()&.-]+", q.lower())
    return [' '.join(w[i:j]) for i in range(len(w)) for j in range(i + 1, min(len(w), i + maxlen) + 1)]


def repair2(sql, db_path, question=''):
    """返回 (新 SQL 或 None, [(旧值, 新值, 类型)])。"""
    try: ast = sqlglot.parse_one((sql or '').replace('"', "'"), read='sqlite')
    except Exception: return None, []
    if ast is None: return None, []
    D = domains(db_path); amap = _alias_map(ast); ch = []
    for node in list(ast.find_all(exp.EQ)) + list(ast.find_all(exp.NEQ)):
        l, r = node.left, node.right
        if isinstance(l, exp.Column) and isinstance(r, exp.Literal) and r.is_string: col, lit = l, r
        elif isinstance(r, exp.Column) and isinstance(l, exp.Literal) and l.is_string: col, lit = r, l
        else: continue
        dom = _dom_for(col, amap, D)
        if not dom: continue
        v = lit.this; lv = v.lower().strip()
        if lv not in dom:
            m = _oov_match(lv, dom)
            if m and dom[m] != v: lit.set('this', dom[m]); ch.append((v, dom[m], '值域外'))
            continue
    if not ch: return None, []
    try: return ast.sql(dialect='sqlite'), ch
    except Exception: return None, []
