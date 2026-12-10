#!/usr/bin/env python3
"""e113 分歧分解与已有证据清单(测量工具,定义见 MEASURE.md)。
decompose:按两侧执行结果与输出列来源,把一对候选的差异拆成影响答案的分量;
evidence:已有、确定性、零模型的证据,每条只对自己针对的分量投票(+1 投 J,−1 投 W)。"""
import json, os, re, sys
from collections import Counter, defaultdict
E112 = '/data/fxy/workspace/text2sql-multiturn-GPT/src/experiments/e112_single_decision'
sys.path.insert(0, E112)
import ev as E
from sqlglot import exp

_C = json.load(open(os.path.join(E112, 'calib_train.json'), encoding='utf-8'))['ON']
ON = dict(neg_cues=set(_C['neg_cues']), neg_inherit=set(_C['neg_inherit']), neg_absent=_C['neg_absent'],
          inherit_cells={tuple(c) for c in _C['inherit_cells']}, chain=False, ground=False, A1=set(), A2=set())

ORD = defaultdict(lambda: defaultdict(list)); FK = defaultdict(dict); NAT = {}
for d in json.load(open('data/sparc/tables.json')):
    db = d['db_id']; tabs = [t.lower() for t in d['table_names_original']]; names = d['column_names_original']
    for i, (ti, cn) in enumerate(names):
        if ti >= 0:
            ORD[db][tabs[ti]].append(cn.lower()); NAT[(db, tabs[ti], cn.lower())] = d['column_names'][i][1].lower()
    for a, b in d['foreign_keys']:
        FK[db][(tabs[names[a][0]], names[a][1].lower())] = (tabs[names[b][0]], names[b][1].lower())


def canon(db, t, c):
    p, seen = (t, c), set()
    while p in FK[db] and p not in E.SCH[db]['sib'] and p not in seen:
        seen.add(p); p = FK[db][p]
    return p


def provenance(sql, db):
    a = E.parse(sql, db)
    sel = E.main_select(a) if a is not None else None
    if sel is None: return None
    amap, direct = E.scope_of(sel); out = []
    for e in sel.selects:
        ee = e.this if isinstance(e, exp.Alias) else e
        if isinstance(ee, exp.Star):
            if not direct: return None
            for _, t in direct: out += [('COL',) + canon(db, t, c) for c in ORD[db].get(t, [])]
        elif isinstance(ee, exp.Column) and isinstance(ee.this, exp.Star):
            t = amap.get((ee.table or '').lower())
            if not t: return None
            out += [('COL',) + canon(db, t, c) for c in ORD[db].get(t, [])]
        elif isinstance(ee, exp.Column):
            _, t = E.inst_of(ee, db)
            if not t: return None
            out.append(('COL',) + canon(db, t, ee.name.lower()))
        elif ee.find(exp.AggFunc) is not None:
            ag = ee.find(exp.AggFunc); args = []
            for c in ag.find_all(exp.Column):
                _, t = E.inst_of(c, db); args.append(canon(db, t, c.name.lower()) if t else ('?', c.name.lower()))
            out.append(('AGG', type(ag).__name__.lower(), tuple(sorted(set(args))), ag.find(exp.Distinct) is not None))
        else:
            out.append(('EXPR', ee.sql()))
    return out


def norm(v):
    if v is None: return None
    if isinstance(v, float) and v.is_integer(): v = int(v)
    return str(v).strip().lower()


_EX = {}
def ex(sql, db):
    k = (sql, db)
    if k not in _EX:
        e = E.executor.run(sql or '', db)
        _EX[k] = None if e.status != 'ok' else (list(map(tuple, e.rows)), len(e.columns))
    return _EX[k]


def decompose(W, J):
    """W / J:dict(rows, ncols, prov)。返回 {分量: 细分}。"""
    comps = {}; Rw, Rj, pw, pj = W['rows'], J['rows'], W['prov'], J['prov']
    if bool(Rw) != bool(Rj): comps['E'] = 'W 为空' if not Rw else 'J 为空'
    if pw is None or pj is None or len(pw) != W['ncols'] or len(pj) != J['ncols']:
        comps['?'] = '输出列来源无法解析'; return comps
    if Counter(pw) != Counter(pj):
        ow, oj = set(pw), set(pj)
        comps['O'] = 'W 少输出列' if ow < oj else ('W 多输出列' if oj < ow else ('列重复次数不同' if ow == oj else '输出列不同'))
    aggw, aggj = all(p[0] == 'AGG' for p in pw), all(p[0] == 'AGG' for p in pj)
    if aggw != aggj:
        comps['C'] = 'W 聚合 / J 明细' if aggw else 'W 明细 / J 聚合'
    elif aggw and Rw and Rj and 'O' not in comps:
        if sorted(tuple(map(norm, r)) for r in Rw) != sorted(tuple(map(norm, r)) for r in Rj): comps['AV'] = '聚合值不同'
    if Rw and Rj and (len(Rw) == 1) != (len(Rj) == 1):
        comps['K'] = 'W 单行' if len(Rw) == 1 else 'J 单行'
    if 'E' in comps or aggw or aggj: return comps
    shared = [p for p in set(pw) & set(pj) if p[0] == 'COL']
    if not shared:
        comps['?'] = '无共享普通列'; return comps
    iw = [pw.index(p) for p in shared]; ij = [pj.index(p) for p in shared]
    Sw = [tuple(norm(r[i]) for i in iw) for r in Rw]; Sj = [tuple(norm(r[i]) for i in ij) for r in Rj]
    dw, dj = set(Sw), set(Sj)
    if dw != dj:
        comps['S'] = 'W ⊂ J' if dw < dj else ('W ⊃ J' if dw > dj else ('交叠' if dw & dj else '不相交'))
    elif Counter(Sw) != Counter(Sj) and set(pw) == set(pj):
        comps['M'] = '重复次数不同'
    return comps


def contradiction(sql, db):
    a = E.parse(sql, db)
    if a is None: return False
    for sel in a.find_all(exp.Select):
        wh = sel.args.get('where')
        if wh is None: continue
        eq = defaultdict(set)
        for at in E.flat_and(wh.this):
            if not isinstance(at, exp.EQ): continue
            c, l = at.this, at.expression
            if isinstance(l, exp.Column) and isinstance(c, exp.Literal): c, l = l, c
            if isinstance(c, exp.Column) and isinstance(l, exp.Literal):
                al, t = E.inst_of(c, db)
                eq[(al or t or '', c.name.lower())].add(E._nv(str(l.this)))
        if any(len(v) >= 2 for v in eq.values()): return True
    return False


def _subset_prev(side, prev):
    if not side['rows'] or side['prov'] is None or prev is None or not prev['rows'] or prev['prov'] is None: return None
    if any(p[0] == 'AGG' for p in side['prov']): return None
    shared = [p for p in set(side['prov']) & set(prev['prov']) if p[0] == 'COL']
    if not shared: return None
    i1 = [side['prov'].index(p) for p in shared]; i2 = [prev['prov'].index(p) for p in shared]
    return {tuple(norm(r[i]) for i in i1) for r in side['rows']} <= {tuple(norm(r[i]) for i in i2) for r in prev['rows']}


def _mentioned(db, p, ql):
    if p[0] != 'COL': return False
    names = {NAT.get((db, p[1], p[2]), ''), p[2].replace('_', ' ')}
    return any(n and len(n) >= 3 and re.search(rf'(?<![a-z0-9]){re.escape(n)}s?(?![a-z0-9])', ql) for n in names)


ALLINFO = r"\b(all (the )?(information|info|details|data|attributes)|everything|all columns)\b"
DISTINCT = r"\b(distinct|different|unique)\b"
COVER = {'F': {'E', 'O', 'C', 'AV', 'K', 'S', 'M'}, 'S': {'S', 'AV', 'M', 'E'}, 'C': {'C', 'K', 'AV'}, 'O': {'O'}, 'M': {'M'}}


def evidence(comps, W, J, db, q, qs, prev):
    ql = q.lower(); cls = E.cue_class(q); votes = []
    def add(name, comp, v):
        if v: votes.append((name, comp, v))
    cs = set(comps)
    # F:整体证伪
    if 'E' in cs: add('F空结果', 'F', +1 if not W['rows'] else -1)
    cw, cj = contradiction(W['sql'], db), contradiction(J['sql'], db)
    if cw != cj: add('F自相矛盾', 'F', +1 if cw else -1)
    # S:行范围
    if cs & {'S', 'AV', 'M', 'E'}:
        wn, jn = E.neg_of(W['sql'], db), E.neg_of(J['sql'], db)
        pn = E.neg_of(prev['sql'], db) if prev else False
        if wn != jn:
            hits = E.neg_cues(q)
            if any(h in ON['neg_cues'] for h in hits): add('S否定·问句线索', 'S', +1 if jn else -1)
            elif pn and cls in ON['neg_inherit']: add('S否定·前轮继承', 'S', +1 if jn else -1)
            elif ON['neg_absent'] and not hits and not pn: add('S否定·期望无否定', 'S', +1 if not jn else -1)
        if cs & {'S', 'AV', 'M'} and prev:
            sw, sj = _subset_prev(W, prev), _subset_prev(J, prev)
            if sw is not None and sj is not None and sw != sj: add(f'S包含前轮·{cls}', 'S', +1 if sj else -1)
        if prev:
            Wat, Jat = E.atoms(W['sql'], db), E.atoms(J['sql'], db)
            K, rep = E.turn_K(ON, db, q, prev['sql'], [], [Wat, Jat])
            if K or rep:
                a, b = E.consistent(Wat, K, rep), E.consistent(Jat, K, rep)
                if a != b: add('S继承条件', 'S', +1 if b else -1)
        add('S取值出处', 'S', E.ground_vote(E.atoms(W['sql'], db), E.atoms(J['sql'], db), qs))
    # C:统计口径 / 基数
    if cs & {'C', 'K', 'AV'} and W['rows'] and J['rows']:
        w1, j1 = len(W['rows']) == 1, len(J['rows']) == 1
        if re.search(r'\bhow many\b', ql) and not re.search(E.EACH, ql):
            wc, jc = w1 and W['ncols'] == 1, j1 and J['ncols'] == 1
            if wc != jc: add('C how many', 'C', +1 if jc else -1)
        if w1 != j1:
            if re.search(E.SUP, ql) and re.search(r'\b(which|what|who|whose)\b', ql) and not re.search(E.PLURAL_TOP, ql) \
                    and not re.search(E.EACH, ql):
                add('C 最高级单数', 'C', +1 if j1 else -1)
            if re.search(E.EACH, ql): add('C each/per', 'C', +1 if not j1 else -1)
    # O:输出目标
    if 'O' in cs and W['prov'] is not None and J['prov'] is not None:
        mw = {p for p in W['prov'] if _mentioned(db, p, ql)}; mj = {p for p in J['prov'] if _mentioned(db, p, ql)}
        if mw != mj and (mw < mj or mj < mw): add('O列名提及', 'O', +1 if mj > mw else -1)
        if re.search(ALLINFO, ql):
            sw = bool((E.state(W['sql'], db) or {}).get('star')); sj = bool((E.state(J['sql'], db) or {}).get('star'))
            if sw != sj: add('O全部信息', 'O', +1 if sj else -1)
        if prev and prev['prov'] is not None:
            ew, ej = Counter(W['prov']) == Counter(prev['prov']), Counter(J['prov']) == Counter(prev['prov'])
            if ew != ej: add(f'O沿用前轮投影·{cls}', 'O', +1 if ej else -1)
    # M:重复度
    if 'M' in cs and re.search(DISTINCT, ql):
        dw, dj = len(set(W['rows'])) == len(W['rows']), len(set(J['rows'])) == len(J['rows'])
        if dw != dj: add('M去重', 'M', +1 if dj else -1)
    return votes


def analyze(args):
    """并行单元:(key, db, q, qs, prev_sql, W_sql, J_sql) → (key, comps, votes)。"""
    key, db, q, qs, prev_sql, Ws, Js = args
    try:
        ew, ej = ex(Ws, db), ex(Js, db)
        if ew is None or ej is None: return key, {'!': '执行失败'}, []
        W = dict(sql=Ws, rows=ew[0], ncols=ew[1], prov=provenance(Ws, db))
        J = dict(sql=Js, rows=ej[0], ncols=ej[1], prov=provenance(Js, db))
        prev = None
        if prev_sql:
            ep = ex(prev_sql, db)
            if ep is not None: prev = dict(sql=prev_sql, rows=ep[0], ncols=ep[1], prov=provenance(prev_sql, db))
        comps = decompose(W, J)
        return key, comps, evidence(comps, W, J, db, q, qs, prev)
    except Exception as e:
        return key, {'!': repr(e)[:80]}, []


def classify(comps, votes, reliable):
    ad = set(comps) - {'!'}
    if not ad: return '无影响答案的分量'
    rv = [(n, c, v) for n, c, v in votes if n in reliable]
    if len({v for _, _, v in rv}) == 2: return '证据冲突'
    if any(c == 'F' for _, c, _ in rv): return '可裁决(证伪)'
    covered = set()
    for _, c, _ in rv: covered |= COVER[c]
    if 'K' in covered and comps.get('S') in ('W ⊂ J', 'W ⊃ J'):
        single = comps.get('K')
        if (single == 'W 单行' and comps['S'] == 'W ⊂ J') or (single == 'J 单行' and comps['S'] == 'W ⊃ J'): covered.add('S')
    if rv and ad <= covered: return '可裁决(全覆盖)'
    return '部分覆盖' if rv else '无可靠证据'
