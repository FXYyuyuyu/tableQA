"""e317 SQL 子句分解与按子句投票合成(sqlglot AST;结构判定一律走 AST,不切字符串)。
规范化:每个 SELECT 作用域内把表别名换成表名(同表出现多次时保留别名),无表名限定的列按 schema 补表名;
子句键:FROM(表多重集 + 连接条件)、SELECT 列表(列序无关)、DISTINCT、WHERE(合取项集合)、GROUP BY、HAVING、ORDER BY、LIMIT。
顶层集合运算(INTERSECT / UNION / EXCEPT)不分解,整条作一个 FROM 键参与投票、不参与合成。"""
import copy
from collections import Counter, defaultdict
import sqlglot
from sqlglot import exp
import lib as L
SCH = L.S.SCH
CLAUSES = ('sel', 'distinct', 'where', 'group', 'having', 'order', 'limit')
ARG = {'sel': 'expressions', 'distinct': 'distinct', 'where': 'where', 'group': 'group', 'having': 'having', 'order': 'order', 'limit': 'limit'}
_N = {}


def _srcs(sel):
    fr = sel.args.get('from_')
    return ([fr.this] if fr else []) + [j.this for j in sel.args.get('joins') or []]


def normalize(sql, db):
    """→ 规范化 AST(已拷贝)或 None。"""
    k = (db, sql)
    if k in _N: return copy.deepcopy(_N[k]) if _N[k] is not None else None
    try:
        e = sqlglot.parse_one(sql, read='sqlite')
        tc = SCH.get(db, {}).get('tab_cols', {})
        for sel in list(e.find_all(exp.Select)):
            srcs = _srcs(sel)
            names = Counter(t.name.lower() for t in srcs if isinstance(t, exp.Table))
            amap = {}
            for t in srcs:
                if isinstance(t, exp.Table):
                    nm = t.name.lower(); al = (t.alias or t.name).lower()
                    amap[al] = nm if names[nm] == 1 else al
                    if names[nm] == 1: amap[nm] = nm
                elif t.alias: amap[t.alias.lower()] = t.alias.lower()
            tabs = [t.name.lower() for t in srcs if isinstance(t, exp.Table) and names[t.name.lower()] == 1]
            for col in list(sel.find_all(exp.Column)):
                if col.find_ancestor(exp.Select) is not sel: continue
                tq = (col.table or '').lower()
                if tq:
                    if tq in amap: col.set('table', exp.to_identifier(amap[tq]))
                else:
                    own = [n for n in tabs if col.name.lower() in tc.get(n, ())]
                    if len(own) == 1 and len(srcs) > 1: col.set('table', exp.to_identifier(own[0]))
            for t in srcs:
                if isinstance(t, exp.Table) and names[t.name.lower()] == 1:
                    t.set('alias', None); t.set('this', exp.to_identifier(t.name.lower()))
        _N[k] = e
    except Exception:
        _N[k] = None
    return copy.deepcopy(_N[k]) if _N[k] is not None else None


def _s(n): return n.sql(dialect='sqlite').lower() if n is not None else ''


def _conj(w):
    if w is None: return ()
    c = w.this
    return tuple(sorted(_s(x) for x in (c.flatten() if isinstance(c, exp.And) else [c])))


def keys(e):
    """规范化 AST → 子句键 dict;顶层集合运算返回 {'from': ('SETOP', 整条)}。"""
    if not isinstance(e, exp.Select): return {'from': ('SETOP', _s(e))}
    srcs = _srcs(e)
    tabs = tuple(sorted(_s(t) for t in srcs))
    ons = []
    for j in e.args.get('joins') or []:
        on = j.args.get('on')
        if on is not None:
            for x in (on.flatten() if isinstance(on, exp.And) else [on]):
                if isinstance(x, exp.EQ): ons.append(tuple(sorted((_s(x.left), _s(x.right)))))
                else: ons.append((_s(x),))
    return dict(**{'from': (tabs, tuple(sorted(ons)))},
                sel=tuple(sorted(_s(x) for x in e.expressions)), distinct=bool(e.args.get('distinct')),
                where=_conj(e.args.get('where')), group=tuple(sorted(_s(x) for x in (e.args['group'].expressions if e.args.get('group') else []))),
                having=_s(e.args.get('having')), order=_s(e.args.get('order')), limit=_s(e.args.get('limit')))


def parsed(t):
    """候选(可执行者)→ [(idx, ast, keys)]。"""
    out = []
    for j, c in enumerate(t['cands']):
        if not c['sql'] or L.res(c['sql'], t['db']) is None: continue
        a = normalize(c['sql'], t['db'])
        if a is None: continue
        out.append((j, a, keys(a)))
    return out


def compose(t, prefer=None, conj=False, P=None):
    """按子句投票合成。先对 FROM 键取多数(平票偏向 prefer 所在组,再按最小槽号);在共享多数 FROM 的候选里逐子句取多数
    (平票偏向 prefer,再按最小槽号);conj=True 时 WHERE 改为逐合取项过半保留。返回 dict(sql, from_votes, n_from, agree) 或 None。"""
    P = parsed(t) if P is None else P
    if not P: return None
    slot = lambda j: t['cands'][j]['slot']
    fg = defaultdict(list)
    for j, a, k in P: fg[k['from']].append((j, a, k))
    def rank(members): return (len(members), any(j == prefer for j, _, _ in members), -min(slot(j) for j, _, _ in members))
    fk = max(fg, key=lambda x: rank(fg[x]))
    if fk[0] == 'SETOP': return None
    M = fg[fk]
    base = next((a for j, a, k in M if j == prefer), None) or min(M, key=lambda m: slot(m[0]))[1]
    base = copy.deepcopy(base); agree = {}
    for cl in CLAUSES:
        if conj and cl == 'where': continue
        votes = defaultdict(list)
        for j, a, k in M: votes[k[cl]].append((j, a))
        win = max(votes, key=lambda v: (len(votes[v]), any(j == prefer for j, _ in votes[v]), -min(slot(j) for j, _ in votes[v])))
        donor = min(votes[win], key=lambda m: (m[0] != prefer, slot(m[0])))[1]
        val = donor.args.get(ARG[cl])
        base.set(ARG[cl], copy.deepcopy(val) if val is not None else None)
        agree[cl] = len(votes[win])
    if conj:
        cnt = Counter(); node = {}
        for j, a, k in M:
            w = a.args.get('where')
            if w is None: continue
            c = w.this
            for x in (c.flatten() if isinstance(c, exp.And) else [c]):
                s = _s(x); cnt[s] += 1; node.setdefault(s, x)
        keep = [copy.deepcopy(node[s]) for s in sorted(cnt) if cnt[s] * 2 > len(M)]
        base.set('where', exp.Where(this=exp.and_(*keep)) if keep else None)
        agree['where'] = min([cnt[s] for s in cnt if cnt[s] * 2 > len(M)] or [len(M)])
    try: sql = base.sql(dialect='sqlite')
    except Exception: return None
    return dict(sql=sql, n_from=len(M), n_all=len(P), agree=agree)
