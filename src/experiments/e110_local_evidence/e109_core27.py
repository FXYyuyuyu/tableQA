#!/usr/bin/env python3
"""候选逻辑分歧类型分析(离线,描述性,不产生选择规则)。
视角一(失败轮):池中有正解却没选中的轮次,胜出候选 vs 与其逻辑最接近的正确候选。
视角二(总体):候选有分歧(≥2 个执行结果簇)的全部轮次,胜出簇代表 vs 第二大簇代表,统计每类分歧下谁更常对。
维度:投影 / 聚合分组 / JOIN / 排序 / 条件范围 / 历史继承 / 指代 / 集合嵌套。全部基于 AST,别名解析到表名。
历史继承以"部署在前一轮提交的 SQL"为参照;指代 = 问句含指代词 且 分歧落在继承 / 表集合 / 投影实体表上。
基线 = 部署收空版(71.40),与 e102/e104 同一选择规则。"""
import json, os, re, sys
import numpy as np
from collections import defaultdict, Counter
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
import sqlglot
from sqlglot import exp
from t2sql import executor
from mtsql.common import bootstrap_paths
bootstrap_paths()

HERE = os.path.dirname(os.path.abspath(__file__))
R = [json.loads(l) for l in open('src/experiments/e103_newpool/cache27.jsonl', encoding='utf-8')]
N = len(R)
NAMES = [c['name'] for c in R[0]['cands']]
SHORT = {'e055_retr_k6': '检索k6', 'e054_retrieval': '检索k4', 'e056_retr_k8': '检索k8',
         'e057_retr_embed': '检索k6向量', 'e005_full_qwen': '无think结构化', 'e007_mult_qwen': '无think多重性',
         'e020_think_iso_retrieval': '检索k2同构', 'NL_only': '仅问句历史'}
COLS = {}
for db in json.load(open('data/sparc/tables.json')):
    tabs = [t.lower() for t in db['table_names_original']]
    m = defaultdict(set)
    for ti, cn in db['column_names_original']:
        if ti >= 0: m[tabs[ti]].add(cn.lower())
    COLS[db['db_id']] = m
ALLCOLS = {d: set().union(*m.values()) if m else set() for d, m in COLS.items()}
SIGN = np.array([-1, 1, 1, -1, -1, 1], float)
_EX = {}


def ex_of(sql, db):
    k = (db, sql)
    if k not in _EX:
        e = executor.run(sql or '', db)
        _EX[k] = None if e.status != 'ok' else \
            (tuple(sorted(e.rows)), len(e.columns), tuple(c.lower() for c in e.columns))
    return _EX[k]


def form(s):
    s = ' ' + re.sub(r'\s+', ' ', (s or '').strip().lower()) + ' '
    return np.array([int(s.count('select') > 1), int('distinct' in s), int(s.count(' join ') >= 2),
                     int(bool(re.search(r'\bgroup by\b', s))),
                     int(bool(re.search(r'\b(count|sum|avg|min|max)\s*\(', s))),
                     int(bool(re.search(r'\bas t\d\b', s)))], float)


# ------------------------------------------------------------------ AST 规范化
def resolve(ast, db):
    scope = {}
    for sel in ast.find_all(exp.Select):
        amap, direct = {}, []
        items = []
        frm = sel.args.get('from') or sel.args.get('from_')
        if frm is not None: items.append(frm.this)
        for j in sel.args.get('joins') or []: items.append(j.this)
        for it in items:
            if isinstance(it, exp.Table) and it.name:
                nm = it.name.lower(); amap[(it.alias or nm).lower()] = nm; amap[nm] = nm; direct.append(nm)
        scope[id(sel)] = (amap, direct)
    for c in list(ast.find_all(exp.Column)):
        if not c.name or isinstance(c.this, exp.Star): continue
        nm = c.name.lower(); q = (c.table or '').lower()
        if not q and c.this.args.get('quoted') and nm not in ALLCOLS.get(db, set()):
            c.replace(exp.Literal.string(c.name)); continue          # "History" 这类双引号字符串
        tbl = ''; s = c.find_ancestor(exp.Select)
        while s is not None:
            amap, direct = scope.get(id(s), ({}, []))
            if q:
                if q in amap: tbl = amap[q]; break
            else:
                hit = [t for t in direct if nm in COLS.get(db, {}).get(t, set())]
                if len(hit) == 1: tbl = hit[0]; break
                if len(direct) == 1: tbl = direct[0]; break
            s = s.find_ancestor(exp.Select)
        if not tbl and q: tbl = q
        c.set('table', exp.to_identifier(tbl) if tbl else None)
        c.set('this', exp.to_identifier(nm))
    for t in ast.find_all(exp.Table):
        if t.name:
            t.set('alias', None); t.set('this', exp.to_identifier(t.name.lower()))
    return ast


def main_select(ast):
    n = ast
    while isinstance(n, (exp.Union, exp.Except, exp.Intersect, exp.Subquery)): n = n.this
    return n if isinstance(n, exp.Select) else None


def flat_and(n):
    if isinstance(n, exp.And): return flat_and(n.this) + flat_and(n.expression)
    if isinstance(n, exp.Paren): return flat_and(n.this)
    return [n]


def own(node, sel):
    return node.find_ancestor(exp.Select) is sel


_ST = {}


def state(sql, db):
    k = (db, sql)
    if k in _ST: return _ST[k]
    try:
        ast = sqlglot.parse_one(sql or '', read='sqlite')
        ast = resolve(ast, db); sel = main_select(ast)
    except Exception:
        _ST[k] = None; return None
    if sel is None:
        _ST[k] = None; return None
    S = {}
    S['setops'] = tuple(sorted(type(x).__name__ for x in ast.find_all(exp.Union, exp.Except, exp.Intersect)))
    S['n_select'] = len(list(ast.find_all(exp.Select)))
    S['tables'] = frozenset(t.name for t in ast.find_all(exp.Table) if t.name)
    edges = set()
    for j in sel.args.get('joins') or []:
        on = j.args.get('on')
        if on is None: continue
        for eq in on.find_all(exp.EQ):
            a, b = eq.this, eq.expression
            if isinstance(a, exp.Column) and isinstance(b, exp.Column):
                edges.add(frozenset({f'{a.table}.{a.name}', f'{b.table}.{b.name}'}))
    S['join_edges'] = frozenset(edges)
    proj, ptabs, star = [], set(), False
    for e in sel.selects:
        ee = e.this if isinstance(e, exp.Alias) else e
        if isinstance(ee, exp.Star) or (isinstance(ee, exp.Column) and isinstance(ee.this, exp.Star)):
            star = True; proj.append('*'); continue
        if ee.find(exp.AggFunc) is not None:
            proj.append('AGG')
        else:
            proj.append(ee.sql()); ptabs |= {c.table for c in ee.find_all(exp.Column) if c.table}
    S['proj'] = tuple(proj); S['star'] = star; S['ptabs'] = frozenset(ptabs)
    S['distinct'] = bool(sel.args.get('distinct'))
    aggs = [a for a in sel.find_all(exp.AggFunc) if own(a, sel)]
    S['agg_funcs'] = frozenset(type(a).__name__.upper() for a in aggs)
    S['aggs'] = frozenset(a.sql() for a in aggs)
    gb = sel.args.get('group')
    S['group'] = frozenset(x.sql() for x in gb.expressions) if gb else frozenset()
    hv = sel.args.get('having'); S['having'] = hv.this.sql() if hv is not None else ''
    od = sel.args.get('order'); S['order'] = tuple(o.sql() for o in od.expressions) if od else ()
    S['order_keys'] = tuple(o.this.sql() for o in od.expressions) if od else ()
    lm = sel.args.get('limit')
    S['limit'] = (lm.args.get('expression') or lm.this).sql() if lm is not None else ''
    wh = sel.args.get('where')
    atoms = flat_and(wh.this) if wh is not None else []
    S['where'] = frozenset(a.sql() for a in atoms)
    S['atom_key'] = {a.sql(): (frozenset(f'{c.table}.{c.name}' for c in a.find_all(exp.Column) if own(c, sel)),
                               type(a).__name__) for a in atoms}
    S['atom_nsub'] = {a.sql(): len(list(a.find_all(exp.Select))) for a in atoms}
    S['notin'] = any(isinstance(a, exp.Not) and isinstance(a.this, exp.In) and a.this.args.get('query') is not None for a in atoms)
    S['insub'] = any(isinstance(a, exp.In) and a.args.get('query') is not None for a in atoms)
    S['has_or'] = wh is not None and any(own(o, sel) for o in wh.find_all(exp.Or))
    S['neg'] = bool(wh is not None and any(own(x, sel) for x in wh.find_all(exp.Not, exp.NEQ))) or 'Except' in S['setops']
    _ST[k] = S
    return S


ANAPHOR = re.compile(r"\b(it|its|they|them|their|theirs|those|these|ones|he|she|his|her|which one|that one|this one|the same)\b", re.I)


def diff(W, C, prev, q, turn_id):
    L = {}
    setop_diff = W['setops'] != C['setops']
    rewrite = None
    if setop_diff:
        if ('Except' in W['setops'] and C['notin']) or ('Except' in C['setops'] and W['notin']):
            rewrite = '否定的表达形式不同(NOT IN ↔ EXCEPT)'
        elif ('Intersect' in W['setops'] and C['insub']) or ('Intersect' in C['setops'] and W['insub']):
            rewrite = '交集的表达形式不同(IN 子查询 ↔ INTERSECT)'
    if W['proj'] != C['proj'] or W['distinct'] != C['distinct']:
        sub = []
        if W['star'] != C['star']:
            other = [x for x in (C['proj'] if W['star'] else W['proj']) if x != '*']
            if other and all(x == 'AGG' for x in other):
                sub.append('胜出用 * / 正确用聚合' if W['star'] else '胜出用聚合 / 正确用 *')
            else:
                sub.append('胜出用 * / 正确用具名列' if W['star'] else '胜出用具名列 / 正确用 *')
        elif len(W['proj']) > len(C['proj']): sub.append('胜出多输出列')
        elif len(W['proj']) < len(C['proj']): sub.append('胜出少输出列')
        elif set(W['proj']) != set(C['proj']): sub.append('输出列不同')
        elif W['proj'] != C['proj']: sub.append('输出列顺序不同')
        if W['distinct'] != C['distinct']: sub.append('胜出多 DISTINCT' if W['distinct'] else '胜出少 DISTINCT')
        if sub: L['投影'] = sub
    sub = []
    if W['agg_funcs'] != C['agg_funcs']:
        if W['agg_funcs'] and not C['agg_funcs']: sub.append('胜出多了聚合')
        elif C['agg_funcs'] and not W['agg_funcs']: sub.append('胜出缺了聚合')
        else: sub.append('聚合函数不同')
    elif W['aggs'] != C['aggs']: sub.append('聚合对象不同')
    if W['group'] != C['group']:
        if not W['group']: sub.append('胜出缺 GROUP BY')
        elif not C['group']: sub.append('胜出多 GROUP BY')
        else: sub.append('分组键不同')
    if W['having'] != C['having']:
        sub.append('胜出多 HAVING' if W['having'] and not C['having'] else
                   ('胜出缺 HAVING' if C['having'] and not W['having'] else 'HAVING 条件不同'))
    if sub: L['聚合分组'] = sub
    if W['tables'] != C['tables']:
        L['JOIN'] = ['胜出多连了表' if W['tables'] > C['tables'] else
                     ('胜出少连了表' if W['tables'] < C['tables'] else '用的表不同')]
    elif W['join_edges'] != C['join_edges']:
        L['JOIN'] = ['连接路径不同']
    sub = []
    if W['order_keys'] != C['order_keys'] or W['order'] != C['order']:
        if bool(W['order']) != bool(C['order']): sub.append('胜出多排序' if W['order'] else '胜出缺排序')
        elif W['order_keys'] != C['order_keys']: sub.append('排序键不同')
        else: sub.append('排序方向不同')
    if W['limit'] != C['limit']:
        sub.append('胜出多 LIMIT' if W['limit'] and not C['limit'] else
                   ('胜出缺 LIMIT' if C['limit'] and not W['limit'] else 'LIMIT 数值不同'))
    if sub: L['排序'] = sub
    if setop_diff:
        if W['neg'] != C['neg']: L['条件范围'] = ['胜出多了否定' if W['neg'] else '胜出缺了否定']
    elif W['where'] != C['where'] or W['has_or'] != C['has_or'] or W['neg'] != C['neg']:
        oW, oC = W['where'] - C['where'], C['where'] - W['where']
        sub = []
        if oW or oC:
            kW = {W['atom_key'][a] for a in oW}; kC = {C['atom_key'][a] for a in oC}
            colsW = {k[0] for k in kW}; colsC = {k[0] for k in kC}
            same_col = colsW & colsC
            if same_col:
                opsW = {k[1] for k in kW if k[0] in same_col}; opsC = {k[1] for k in kC if k[0] in same_col}
                sub.append('同一列上取值不同' if opsW & opsC else '同一列上运算符不同')
            if oW and not oC: sub.append('胜出多一个条件(过严)')
            elif oC and not oW: sub.append('胜出少一个条件(过宽)')
            elif not same_col: sub.append('条件落在不同列上')
        if W['has_or'] != C['has_or']: sub.append('AND / OR 范围不同')
        if W['neg'] != C['neg']: sub.append('胜出多了否定' if W['neg'] else '胜出缺了否定')
        if sub: L['条件范围'] = sub
    if setop_diff:
        L['集合嵌套'] = [rewrite] if rewrite else ['集合运算不同' if W['setops'] and C['setops'] else
                                                ('胜出用了集合运算' if W['setops'] else '正确用了集合运算')]
    else:
        oW, oC = W['where'] - C['where'], C['where'] - W['where']
        rW = W['n_select'] - sum(W['atom_nsub'][a] for a in oW)
        rC = C['n_select'] - sum(C['atom_nsub'][a] for a in oC)
        if rW != rC:
            L['集合嵌套'] = ['胜出嵌套更多' if rW > rC else '胜出嵌套更少']
    if prev is not None and turn_id > 0:
        sub = []
        iW, iC = W['where'] & prev['where'], C['where'] & prev['where']
        if iW != iC and not setop_diff:
            sub.append('胜出多继承了前轮条件' if iW > iC else ('胜出漏继承前轮条件' if iW < iC else '继承的前轮条件不同'))
        rW, rC = W['proj'] == prev['proj'], C['proj'] == prev['proj']
        if rW != rC: sub.append('胜出沿用前轮投影' if rW else '正确沿用前轮投影')
        tW, tC = W['tables'] >= prev['tables'], C['tables'] >= prev['tables']
        if tW != tC: sub.append('胜出保留前轮全部表' if tW else '正确保留前轮全部表')
        if sub: L['历史继承'] = sub
    if turn_id > 0 and ANAPHOR.search(q):
        if '历史继承' in L or W['tables'] != C['tables'] or (W['ptabs'] and C['ptabs'] and W['ptabs'] != C['ptabs']):
            L['指代'] = ['问句含指代词,分歧落在继承 / 表集合 / 投影实体表']
    return L


DIMS = ['投影', '聚合分组', 'JOIN', '排序', '条件范围', '历史继承', '指代', '集合嵌套']
CORE = [d for d in DIMS if d != '指代']

# ------------------------------------------------------------------ 部署选择
SIG, COL, FRM, TS = [], [], [], []
for r in R:
    db = r['db_id']; ss, cc, ff, tt = [], [], [], []
    for c in r['cands']:
        e = ex_of(c['sql'], db)
        ss.append(None if e is None else ((e[0], e[1]) if e[0] else ((), e[2])))
        cc.append(None if e is None else e[2]); ff.append(float(SIGN @ form(c['sql'])))
        tt.append(bool(c['ts']))
    SIG.append(ss); COL.append(cc); FRM.append(ff); TS.append(tt)
TSA = np.array(TS)


def clusters(t):
    g = defaultdict(list)
    for i in range(len(R[t]["cands"])):
        if SIG[t][i] is not None: g[SIG[t][i]].append(i)
    return g


def rep(mem, t):
    if len(mem) < 2: return min(mem)
    lv = [i for i in mem if COL[t][i] is not None]
    if len(lv) >= 2:
        cc = Counter(COL[t][i] for i in lv)
        top = max(cc.items(), key=lambda kv: kv[1])[0]
        lv = [i for i in lv if COL[t][i] == top]
    else: lv = mem
    return max(lv, key=lambda i: (FRM[t][i], -i))


KEY = lambda g: (lambda s: (len(g[s]), -min(g[s])))
P, WS = [], []
for t in range(N):
    g = clusters(t)
    if not g: P.append(0); WS.append(None); continue
    s = max(g, key=KEY(g)); P.append(rep(g[s], t)); WS.append(s)
OK = np.array([TS[t][P[t]] for t in range(N)])
POS = {(r['dialog_id'], r['turn_id']): t for t, r in enumerate(R)}
print(f'部署收空版 QM-TS {100*OK.mean():.2f}')


def prev_state(t):
    r = R[t]
    tp = POS.get((r['dialog_id'], r['turn_id'] - 1))
    return None if tp is None else state(R[tp]['cands'][P[tp]]['sql'], R[tp]['db_id'])


# ================================================================== 视角一
sel_turns = [t for t in range(N) if not OK[t] and TSA[t].any()]
recs, parse_fail = [], 0
for t in sel_turns:
    r = R[t]; db = r['db_id']
    W = state(r['cands'][P[t]]['sql'], db)
    if W is None: parse_fail += 1; continue
    pv = prev_state(t)
    g = clusters(t)
    best = None
    for i in range(len(R[t]["cands"])):
        if not TS[t][i]: continue
        C = state(r['cands'][i]['sql'], db)
        if C is None: continue
        L = diff(W, C, pv, r['question'], r['turn_id'])
        nd = sum(1 for d in CORE if d in L)
        csz = len(g.get(SIG[t][i], [])) if SIG[t][i] is not None else 0
        key = (nd, -csz, i)
        if best is None or key < best[0]: best = (key, i, L, csz)
    if best is None: parse_fail += 1; continue
    _, ci, L, csz = best
    wsz = len(g[WS[t]])
    rel = ('同簇' if SIG[t][ci] == WS[t] else ('平票' if csz == wsz else '正解为少数派'))
    tp = POS.get((r['dialog_id'], r['turn_id'] - 1))
    recs.append(dict(t=t, dialog=r['dialog_id'], turn=r['turn_id'], db=db, question=r['question'],
                     rel=rel, w=P[t], c=ci, wsz=wsz, csz=csz, labels=L,
                     w_sql=r['cands'][P[t]]['sql'], c_sql=r['cands'][ci]['sql'], gold=r['gold'],
                     prev_sql=(R[tp]['cands'][P[tp]]['sql'] if tp is not None else None),
                     prev_ok=(bool(OK[tp]) if tp is not None else None),
                     w_members=[SHORT[NAMES[i]] for i in g[WS[t]]],
                     c_members=([SHORT[NAMES[i]] for i in g[SIG[t][ci]]] if SIG[t][ci] is not None else [])))

n1 = len(recs)
print('\n' + '=' * 96)
print(f'视角一  选择层失败轮 {len(sel_turns)} 轮(可解析 {n1},解析失败 {parse_fail})')
print('=' * 96)
print('  与正确候选的关系:', dict(Counter(x['rel'] for x in recs)))
nd = Counter(sum(1 for d in CORE if d in x['labels']) for x in recs)
print('  分歧维度数(不计"指代"):', {k: nd[k] for k in sorted(nd)})

print(f"\n{'维度':<10}{'出现轮数':>8}{'占比':>8}{'唯一分歧维度':>12}  |  按关系:同簇 / 平票 / 少数派")
dimtab = {}
for d in DIMS:
    xs = [x for x in recs if d in x['labels']]
    solo = sum(1 for x in xs if d != '指代' and sum(1 for e in CORE if e in x['labels']) == 1)
    rc = Counter(x['rel'] for x in xs)
    dimtab[d] = dict(n=len(xs), solo=solo, rel=dict(rc))
    print(f'{d:<10}{len(xs):>8}{100*len(xs)/n1:>7.1f}%{solo:>12}  |  '
          f"{rc.get('同簇',0):>3} / {rc.get('平票',0):>3} / {rc.get('正解为少数派',0):>3}")

print('\n  细分方向(出现轮数,前 30):')
subc = Counter((d, s) for x in recs for d, ss in x['labels'].items() for s in ss)
for (d, s), v in subc.most_common(30):
    print(f'    {d:<8} {s:<34}{v:>4}')

pairs = Counter()
for x in recs:
    ds = sorted(d for d in CORE if d in x['labels'])
    for a in range(len(ds)):
        for b in range(a + 1, len(ds)): pairs[(ds[a], ds[b])] += 1
print('\n  维度共现(前 10):', ', '.join(f'{a}+{b} {v}' for (a, b), v in pairs.most_common(10)))

print('\n  历史继承分歧时,前一轮已提交 SQL 本身是否正确:',
      dict(Counter(x['prev_ok'] for x in recs if '历史继承' in x['labels'])))

print('\n  各路候选站在哪一边(出现在"正确簇" / "胜出簇"的次数;每维度内统计):')
print(f"    {'维度':<8}" + ''.join(f'{SHORT[n]:>12}' for n in NAMES))
routes = {}
for d in DIMS:
    xs = [x for x in recs if d in x['labels'] and x['rel'] != '同簇']
    cc = Counter(m for x in xs for m in x['c_members']); wc = Counter(m for x in xs for m in x['w_members'])
    routes[d] = {SHORT[n]: [cc.get(SHORT[n], 0), wc.get(SHORT[n], 0)] for n in NAMES}
    print(f'    {d:<8}' + ''.join(f"{str(cc.get(SHORT[n],0))+'/'+str(wc.get(SHORT[n],0)):>12}" for n in NAMES))

# ================================================================== 视角二
print('\n' + '=' * 96)
print('视角二  全部分歧轮:胜出簇代表 vs 第二大簇代表 —— 每类分歧下谁更常对')
print('=' * 96)
pop = Counter(); popd = defaultdict(Counter); n2 = 0
for t in range(N):
    g = clusters(t)
    if len(g) < 2: continue
    order = sorted(g, key=KEY(g), reverse=True)
    s2 = order[1]; j = rep(g[s2], t); r = R[t]
    W = state(r['cands'][P[t]]['sql'], r['db_id']); C = state(r['cands'][j]['sql'], r['db_id'])
    if W is None or C is None: continue
    n2 += 1
    L = diff(W, C, prev_state(t), r['question'], r['turn_id'])
    L = {d: [x.replace('正确', '次簇') for x in ss] for d, ss in L.items()}
    out = ('胜出对' if TS[t][P[t]] and not TS[t][j] else
           ('次簇对' if TS[t][j] and not TS[t][P[t]] else ('都对' if TS[t][j] else '都错')))
    pop[out] += 1
    for d, ss in L.items():
        popd[(d, '*')][out] += 1
        for s in ss: popd[(d, s)][out] += 1
print(f'  分歧轮 {n2}:', dict(pop))
print(f"\n  {'维度 / 细分':<44}{'n':>5}{'胜出对':>7}{'次簇对':>7}{'都错':>6}{'次簇对占决定性':>14}")
rows2 = []
for (d, s), c in popd.items():
    n = sum(c.values()); dec = c['胜出对'] + c['次簇对']
    rows2.append(dict(dim=d, sub=s, n=n, w=c['胜出对'], c=c['次簇对'], both_wrong=c['都错'],
                      c_share=(c['次簇对'] / dec if dec else None)))
for x in sorted(rows2, key=lambda x: (DIMS.index(x['dim']), x['sub'] != '*', -x['n'])):
    if x['n'] < 8: continue
    lab = f"{x['dim']}" if x['sub'] == '*' else f"  {x['sub']}"
    cs = '—' if x['c_share'] is None else f"{100*x['c_share']:.1f}%"
    flag = '  ◀ 次簇更常对' if x['c_share'] is not None and x['c_share'] >= 0.5 and x['w'] + x['c'] >= 8 else ''
    print(f"  {lab:<44}{x['n']:>5}{x['w']:>7}{x['c']:>7}{x['both_wrong']:>6}{cs:>14}{flag}")

# ================================================================== 实例
print('\n' + '=' * 96)
print('实例:视角一最常见的 6 个细分方向,各 2 例(胜出 = 部署选中;正确 = 与之最接近的正确候选)')
print('=' * 96)
for (d, s), v in subc.most_common(6):
    print(f'\n--- {d} · {s}({v} 轮)')
    for x in [x for x in recs if s in x['labels'].get(d, [])][:2]:
        print(f"  [{x['dialog']}-{x['turn']} {x['db']} · {x['rel']} {x['wsz']}票 vs {x['csz']}票]  Q: {x['question']}")
        if x['prev_sql']: print(f"    前轮提交: {x['prev_sql'][:150]}")
        print(f"    胜出    : {x['w_sql'][:150]}")
        print(f"    正确    : {x['c_sql'][:150]}")

json.dump(dict(view1=dict(n=n1, parse_fail=parse_fail, dims=dimtab,
                          subs=[[d, s, v] for (d, s), v in subc.most_common()],
                          pairs=[[a, b, v] for (a, b), v in pairs.most_common()], routes=routes),
               view2=dict(n=n2, outcome=dict(pop), rows=rows2),
               records=[{k: v for k, v in x.items()} for x in recs]),
          open(os.path.join(HERE, 'logic_divergence.json'), 'w'), ensure_ascii=False, indent=1)
print('\n写出 logic_divergence.json')
