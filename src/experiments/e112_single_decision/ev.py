#!/usr/bin/env python3
"""e112 共享实现(train 标定与 dev 评测共用同一份定义,见 PREREG.md):
条件原子(含子查询、带表角色)/ 否定判定与否定短语 / 追问类别 / 两侧放置的替换判定 / 多轮参照集 K /
对比式取值落地 / R4 恒空反连接修复 / 与 e109 相同的执行签名选择。"""
import json, os, re, sys, io, contextlib
from collections import Counter, defaultdict
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
os.chdir(REPO); sys.path.insert(0, REPO); sys.path.insert(0, REPO + '/src')
from mtsql.common import bootstrap_paths
bootstrap_paths()
from t2sql import executor
import numpy as np
import sqlglot
from sqlglot import exp

SRC = 'src/experiments/e109_logic_divergence/logic_divergence.py'
_src = open(SRC, encoding='utf-8').read()
assert "sel.args.get('from') or sel.args.get('from_')" in _src
_g = {'__name__': 'e109_head', '__file__': SRC}
with contextlib.redirect_stdout(io.StringIO()):
    exec(compile(_src[:_src.index('# ------------------------------------------------------------------ 部署选择')], 'e109_head', 'exec'), _g)
resolve, flat_and, state, diff, main_select, own, form = (_g[k] for k in
    ('resolve', 'flat_and', 'state', 'diff', 'main_select', 'own', 'form'))
SIGN = _g['SIGN']

# ------------------------------------------------------------------ 模式信息
SCH = {}
for d in json.load(open('data/sparc/tables.json')):
    tabs = [t.lower() for t in d['table_names_original']]; names = d['column_names_original']
    cols = defaultdict(set); pk = defaultdict(set)
    for i, (ti, cn) in enumerate(names):
        if ti >= 0: cols[tabs[ti]].add(cn.lower())
    for i in d['primary_keys']:
        for ii in (i if isinstance(i, list) else [i]):
            pk[tabs[names[ii][0]]].add(names[ii][1].lower())
    grp = defaultdict(list)
    for a, b in d['foreign_keys']: grp[(tabs[names[a][0]], b)].append(names[a][1].lower())
    sib = set()                                     # 有兄弟外键(引用同一主键)的外键列 → 表角色有歧义
    for (ta, _), cs in grp.items():
        if len(set(cs)) >= 2: sib |= {(ta, c) for c in cs}
    SCH[d['db_id']] = dict(cols=cols, pk=pk, sib=sib)

# ------------------------------------------------------------------ 问句线索(同 e110,no 细分为短语)
REPLACE = r"\b(what|how) about\b|\binstead\b"
REFINE_CORE = r"\b(of|among|from|within|for) (those|these|them|that one|the above)\b|\bwhich (one )?of (those|these|them)\b"
ALSO = r"\balso\b"; ONLY = r"\b(only|just)\b"
ANAPH = r"\b(it|its|they|them|their|theirs|those|these|ones|he|she|his|her)\b"
NUMW = {'one': '1', 'two': '2', 'three': '3', 'four': '4', 'five': '5', 'six': '6', 'seven': '7', 'eight': '8',
        'nine': '9', 'ten': '10', 'twenty': '20', 'hundred': '100', 'single': '1', 'once': '1', 'twice': '2'}
NEG_CUES = {'not': r"\bnot\b", "n't": r"n't\b", 'never': r"\bnever\b", 'none': r"\bnone\b",
            'without': r"\bwithout\b", 'except': r"\bexcept\b", 'exclude': r"\bexclud(e|es|ed|ing)\b",
            'other than': r"\bother than\b", 'neither/nor': r"\b(neither|nor)\b",
            'N1 with/have no': r"\b(with|have|has|had|having) no\b", 'N2 there is no': r"\bthere (is|are|was|were) no\b"}
N3 = r"\bno\b"


def cue_class(q):
    q = q.lower()
    if re.search(REPLACE, q): return 'replace'
    if re.search(REFINE_CORE, q): return 'refine'
    if re.search(ALSO, q): return 'also'
    if re.search(ONLY, q): return 'only'
    if re.search(ANAPH, q): return 'anaphor'
    return 'none'


def neg_cues(q):
    ql = q.lower(); hits = [k for k, p in NEG_CUES.items() if re.search(p, ql)]
    if re.search(N3, re.sub(NEG_CUES['N1 with/have no'], ' ', re.sub(NEG_CUES['N2 there is no'], ' ', ql))):
        hits.append('N3 other no')
    return hits


def norm_q(q):
    q = q.lower()
    for w, dg in NUMW.items(): q = re.sub(rf'\b{w}\b', f'{w} {dg}', q)
    return q


# ------------------------------------------------------------------ 解析
def scope_of(sel):
    amap, direct = {}, []
    items = []
    frm = sel.args.get('from') or sel.args.get('from_')
    if frm is not None: items.append(frm.this)
    for j in sel.args.get('joins') or []: items.append(j.this)
    for it in items:
        if isinstance(it, exp.Table) and it.name:
            nm = it.name.lower(); amap[it.alias_or_name.lower()] = nm; amap.setdefault(nm, nm); direct.append((it.alias_or_name.lower(), nm))
    return amap, direct


def inst_of(c, db):
    """列 → (表实例别名, 表名);按作用域由内向外解析。"""
    q = (c.table or '').lower(); nm = c.name.lower(); s = c.find_ancestor(exp.Select)
    while s is not None:
        amap, direct = scope_of(s)
        if q:
            if q in amap: return q, amap[q]
        else:
            hit = [(al, t) for al, t in direct if nm in SCH[db]['cols'].get(t, set())]
            if len(hit) == 1: return hit[0]
            if len(direct) == 1: return direct[0]
        s = s.find_ancestor(exp.Select)
    return None, None


def fix_quoted(a, db):
    allc = {x for cs in SCH[db]['cols'].values() for x in cs}
    for c in list(a.find_all(exp.Column)):
        if not c.table and c.this.args.get('quoted') and c.name.lower() not in allc:
            c.replace(exp.Literal.string(c.name))
    return a


_PA = {}
def parse(sql, db):
    k = (db, sql)
    if k not in _PA:
        try:
            a = sqlglot.parse_one(sql or '', read='sqlite')
            _PA[k] = fix_quoted(a, db) if a is not None else None
        except Exception:
            _PA[k] = None
    return _PA[k]


def role_of(sel, alias, table, db):
    """表实例的角色:只在它经由"有兄弟外键"的列连接时才记录(如 flights.sourceairport),否则为空。"""
    amap, _ = scope_of(sel); roles = set()
    for j in sel.args.get('joins') or []:
        on = j.args.get('on')
        if on is None: continue
        for eq in on.find_all(exp.EQ):
            a, b = eq.this, eq.expression
            if not (isinstance(a, exp.Column) and isinstance(b, exp.Column)): continue
            for x, y in ((a, b), (b, a)):
                if (x.table or '').lower() == alias:
                    ot = amap.get((y.table or '').lower())
                    if ot and (ot, y.name.lower()) in SCH[db]['sib']: roles.add(f'{ot}.{y.name.lower()}')
                    if (table, x.name.lower()) in SCH[db]['sib']: roles.add(f'{table}.{x.name.lower()}')
    return '|'.join(sorted(roles))


_AT = {}
def atoms(sql, db):
    """全部 WHERE 的 AND 原子(含子查询原子)。key = (规范化文本, 表角色)。"""
    k = (db, sql)
    if k in _AT: return _AT[k]
    a = parse(sql, db); out = []
    if a is not None:
        try:
            b = resolve(a.copy(), db)
            wa, wb = list(a.find_all(exp.Where)), list(b.find_all(exp.Where))
            assert len(wa) == len(wb)
            for w1, w2 in zip(wa, wb):
                sel = w1.find_ancestor(exp.Select)
                for x1, x2 in zip(flat_and(w1.this), flat_and(w2.this)):
                    oc = [c for c in x1.find_all(exp.Column) if c.find_ancestor(exp.Select) is sel and c.name]
                    roles, cols = set(), []
                    for c in oc:
                        al, t = inst_of(c, db)
                        if t is None: continue
                        cols.append((t, c.name.lower())); roles.add(role_of(sel, al, t, db))
                    lits = [(bool(l.is_string), str(l.this)) for l in x1.find_all(exp.Literal)
                            if l.find_ancestor(exp.Select) is sel]
                    role = '|'.join(sorted(r for r in roles if r))
                    out.append(dict(key=(x2.sql(), role), cols=tuple(sorted(set(cols))), lits=lits,
                                    sub=x1.find(exp.Select) is not None))
        except Exception:
            out = []
    _AT[k] = out
    return out


def neg_of(sql, db):
    a = parse(sql, db)
    if a is None: return False
    if any(not isinstance(n.this, exp.Is) for n in a.find_all(exp.Not)) or a.find(exp.NEQ) is not None \
            or a.find(exp.Except) is not None:
        return True
    for sel in a.find_all(exp.Select):                         # LEFT JOIN + 被连表列 IS NULL = 反连接
        wh = sel.args.get('where')
        if wh is None: continue
        nulls = {(x.this.table or '').lower() for x in flat_and(wh.this)
                 if isinstance(x, exp.Is) and isinstance(x.this, exp.Column) and isinstance(x.expression, exp.Null)}
        for j in sel.args.get('joins') or []:
            if (j.args.get('side') or '').upper() == 'LEFT' and isinstance(j.this, exp.Table) and j.this.alias_or_name.lower() in nulls:
                return True
    return False


# ------------------------------------------------------------------ R4 恒空反连接修复
def r4_repair(sql, db):
    a = parse(sql, db)
    if a is None: return sql, False
    a = a.copy(); changed = False
    for sel in a.find_all(exp.Select):
        wh = sel.args.get('where')
        if wh is None: continue
        nulls = {((x.this.table or '').lower(), x.this.name.lower()) for x in flat_and(wh.this)
                 if isinstance(x, exp.Is) and isinstance(x.this, exp.Column) and isinstance(x.expression, exp.Null)}
        if not nulls: continue
        for j in sel.args.get('joins') or []:
            if j.args.get('side') or (j.args.get('kind') or 'INNER').upper() != 'INNER' or not isinstance(j.this, exp.Table):
                continue
            al, t = j.this.alias_or_name.lower(), j.this.name.lower()
            keys = set(SCH[db]['pk'].get(t, set()))
            on = j.args.get('on')
            if on is not None:
                keys |= {c.name.lower() for c in on.find_all(exp.Column) if (c.table or '').lower() == al}
            if any(q == al and c in keys for q, c in nulls):
                j.set('side', 'LEFT'); j.set('kind', None); changed = True
    return (a.sql(dialect='sqlite') if changed else sql), changed


# ------------------------------------------------------------------ 库内取值
DOM = {}
def domain(db, tab, col):
    k = (db, tab, col)
    if k not in DOM:
        e = executor.run(f'SELECT DISTINCT "{col}" FROM "{tab}" LIMIT 5000', db)
        DOM[k] = set() if e.status != 'ok' else {str(r[0]).strip().lower() for r in e.rows if r and r[0] is not None}
    return DOM[k]


def _nv(v): return v.lower().strip().strip('%').strip()


# ------------------------------------------------------------------ 替换 / 参照集 K
def replacement(q, ref, sides, db):
    """ref:参照条件列表;sides:各侧条件列表。返回 (被替换 key, 放置不一致 key)。"""
    qn = norm_q(q); qnums = set(re.findall(r'\b\d+(?:\.\d+)?\b', qn))
    rep, amb = set(), set()
    for a in ref:
        if len(a['cols']) != 1 or len(a['lits']) != 1 or a['sub']: continue
        is_s, v = a['lits'][0]; v = _nv(v); (T, c) = a['cols'][0]
        if is_s:
            news = {u for u in domain(db, T, c) if len(u) >= 3 and u != v and
                    re.search(rf'(?<![a-z0-9]){re.escape(u)}(?![a-z0-9])', qn)}
        else:
            news = {n for n in qnums if n != v}
        if not news: continue
        placed = [any(b['cols'] == a['cols'] and b['key'][1] == a['key'][1] and
                      any(bl[0] == is_s and _nv(bl[1]) in news for bl in b['lits']) for b in s) for s in sides]
        if placed and all(placed): rep.add(a['key'])
        elif any(placed): amb.add(a['key'])
    return rep, amb


def ref_set(q, committed_prev, K_prev, sides, db, chain=True):
    base = {}
    for a in (committed_prev or []): base[a['key']] = a
    if chain:
        for a in (K_prev or []): base.setdefault(a['key'], a)
    rep, amb = replacement(q, list(base.values()), sides, db)
    K = [a for k, a in base.items() if k not in rep and k not in amb]
    return K, rep, amb


def consistent(side, K, rep):
    ks = {a['key'] for a in side}
    return all(a['key'] in ks for a in K) and not (rep & ks)


# ------------------------------------------------------------------ 对比式取值落地
def ground_vote(Wat, Jat, qs):
    bw, bj = defaultdict(set), defaultdict(set)
    for side, bb in ((Wat, bw), (Jat, bj)):
        for a in side:
            if len(a['cols']) != 1: continue
            for is_s, v in a['lits']:
                if is_s and _nv(v): bb[(a['cols'][0], a['key'][1])].add(_nv(v))
    votes = []
    for k in bw.keys() & bj.keys():
        dw, dj = bw[k] - bj[k], bj[k] - bw[k]
        if not dw or not dj: continue
        gw, gj = all(v in qs for v in dw), all(v in qs for v in dj)
        if gw != gj: votes.append(+1 if gj else -1)
    if votes and len(set(votes)) == 1: return votes[0]
    return 0


# ------------------------------------------------------------------ 执行签名选择(与 e109 相同)
def exsig(sql, db):
    e = executor.run(sql or '', db)
    if e.status != 'ok': return None
    rows = tuple(sorted(map(tuple, e.rows), key=repr))
    cols = tuple(c.lower() for c in e.columns)
    return (rows, len(cols)) if rows else ((), cols), cols


def rep_of(mem, COL, FRM):
    if len(mem) < 2: return min(mem)
    lv = [i for i in mem if COL[i] is not None]
    if len(lv) >= 2:
        cc = Counter(COL[i] for i in lv)
        top = max(cc.items(), key=lambda kv: kv[1])[0]
        lv = [i for i in lv if COL[i] == top]
    else:
        lv = mem
    return max(lv, key=lambda i: (FRM[i], -i))


def select(SIG, COL, FRM):
    g = defaultdict(list)
    for i, s in enumerate(SIG):
        if s is not None: g[s].append(i)
    if not g: return 0, None, g, []
    key = lambda s: (len(g[s]), -min(g[s]))
    order = sorted(g, key=key, reverse=True)
    w = rep_of(g[order[0]], COL, FRM)
    j = rep_of(g[order[1]], COL, FRM) if len(order) >= 2 else None
    return w, j, g, order


# ------------------------------------------------------------------ 语义决策(同 e110 decision_taxonomy)
def usage(sql, db):
    use = defaultdict(set)
    try:
        ast = resolve(sqlglot.parse_one(sql or '', read='sqlite'), db)
    except Exception:
        return use
    sel = main_select(ast)
    if sel is None: return use
    tabs = lambda node: {c.table for c in node.find_all(exp.Column) if c.table and own(c, sel)}
    for e in sel.selects: use['proj'] |= tabs(e)
    wh = sel.args.get('where')
    if wh is not None:
        use['where'] |= tabs(wh)
        for s2 in wh.find_all(exp.Select): use['where'] |= {t.name for t in s2.find_all(exp.Table) if t.name}
    for key in ('group', 'having', 'order'):
        n = sel.args.get(key)
        if n is not None: use['other'] |= tabs(n)
    for s2 in ast.find_all(exp.Select):
        if s2 is not sel and s2.find_ancestor(exp.Where) is None:
            use['setop'] |= {t.name for t in s2.find_all(exp.Table) if t.name}
    return use


def decisions(W, C, L, uW, uC):
    dec = set()
    if '投影' in L: dec.add('输出目标')
    if 'JOIN' in L:
        dT = W['tables'] ^ C['tables']
        if dT:
            uses = set()
            for t in dT:
                u = uW if t in W['tables'] else uC
                if t in u['proj']: uses.add('proj')
                if t in u['where'] or t in u['setop']: uses.add('where')
                if t in u['other']: uses.add('other')
            if 'proj' in uses: dec.add('输出目标')
            if 'where' in uses: dec.add('筛选范围')
            if 'other' in uses: dec.add('统计口径')
            if not uses: dec.add('关联路径')
        else:
            dec.add('关联路径')
    if '条件范围' in L: dec.add('筛选范围')
    if '聚合分组' in L: dec.add('统计口径')
    if '排序' in L: dec.add('排序截断')
    if '集合嵌套' in L:
        dec.add('表达形式' if '表达形式不同' in L['集合嵌套'][0] else '筛选范围')
    return dec


SUP = r"\b(most|least|highest|lowest|largest|smallest|oldest|youngest|best|worst|maximum|minimum|longest|shortest|earliest|latest|fewest|greatest|biggest|cheapest|newest)\b"
PLURAL_TOP = r"\btop \d+\b|\btop (two|three|four|five|ten)\b|\b(two|three|four|five|ten) (most|least|highest|lowest)\b"
EACH = r"\b(each|every|per|for all|for different|by (each|their|the))\b"


# ------------------------------------------------------------------ 一轮的证据投票
def turn_votes(ON, db, q, qs_all, wsql, jsql, prev_sql, K_prev, ex=None):
    """ON:启用信号;qs_all:截至本轮问句(小写拼接);ex(sql)→(rows_set, n) 用于第 2 级。
    返回 (votes, tier, K_now, dec)。K_now 为本轮参照集(供下一轮链式使用)。"""
    ql = q.lower(); cls = cue_class(q)
    W, C = state(wsql, db), state(jsql, db)
    Wat, Jat = atoms(wsql, db), atoms(jsql, db)
    Pat = atoms(prev_sql, db) if prev_sql else []
    K, rep = turn_K(ON, db, q, prev_sql, K_prev, [Wat, Jat])
    if W is None or C is None: return [], '解析失败', K, set()
    L = diff(W, C, state(prev_sql, db) if prev_sql else None, q, 1 if prev_sql else 0)
    dec = decisions(W, C, L, usage(wsql, db), usage(jsql, db))
    votes, tier = [], None
    if '筛选范围' in dec:
        tier = '第1级'
        wneg, jneg = neg_of(wsql, db), neg_of(jsql, db); pneg = neg_of(prev_sql, db) if prev_sql else False
        if wneg != jneg:
            hits = neg_cues(q); qneg = any(h in ON['neg_cues'] for h in hits)
            if qneg or (pneg and cls in ON['neg_inherit']): votes.append(('E1否定', +1 if jneg else -1))
            elif ON['neg_absent'] and not hits and not pneg: votes.append(('E1否定', +1 if not jneg else -1))
        if K or rep:
            cw, cj = consistent(Wat, K, rep), consistent(Jat, K, rep)
            if cw != cj: votes.append(('E2继承/替换', +1 if cj else -1))
        if ON['ground']:
            v = ground_vote(Wat, Jat, qs_all)
            if v: votes.append(('E3对比取值', v))
    if not votes and dec & {'输出目标', '筛选范围', '排序截断'} and ex is not None:
        tier = '第2级'
        ew, ej = ex(wsql), ex(jsql)
        if cls in ON['A1'] and prev_sql:
            sp = state(prev_sql, db); ep = ex(prev_sql)
            if sp is not None and W['proj'] == sp['proj'] == C['proj'] and ep and ep[0] and ew and ej:
                okw, okj = ew[0] <= ep[0], ej[0] <= ep[0]
                if okw != okj: votes.append(('A1包含', +1 if okj else -1))
        if ew is not None and ej is not None:
            hit = (('how many(无 each/per)' in ON['A2'] and re.search(r'\bhow many\b', ql) and not re.search(EACH, ql)) or
                   ('最高级单数(无 each/per/top N)' in ON['A2'] and re.search(SUP, ql) and re.search(r'\b(which|what|who|whose)\b', ql)
                    and not re.search(PLURAL_TOP, ql) and not re.search(EACH, ql)))
            if hit and (ew[1] == 1) != (ej[1] == 1): votes.append(('A2基数', +1 if ej[1] == 1 else -1))
    return votes, tier, K, dec


def turn_K(ON, db, q, prev_sql, K_prev, sides):
    """本轮参照集 K 与被替换条件;所在单元 (追问类别, 是否替换) 未启用则 K 为空(链在此断开)。"""
    if not prev_sql: return [], set()
    Kc, repc, _ = ref_set(q, atoms(prev_sql, db), K_prev if ON['chain'] else [], sides, db, chain=ON['chain'])
    if (cue_class(q), bool(repc)) in ON['inherit_cells']: return Kc, repc
    return [], set()
