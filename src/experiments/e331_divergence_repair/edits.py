#!/usr/bin/env python3
"""e331 步骤 2(零 GPU,gold 只作上界诊断):池内无 TS 正解的错轮，对每个候选做一步局部 AST 编辑，问"最多能把多少轮改成正解"。
编辑族(每个只改一处):
  删条件 drop  : 去掉 WHERE / HAVING 的一个合取项
  借条件 borrow: 加入同轮其他候选 WHERE 里有、本候选没有的合取项(分歧驱动)
  比较符 cmp   : < ↔ <=、> ↔ >=、< ↔ >
  去重 dist    : SELECT DISTINCT 开 / 关;COUNT(x) ↔ COUNT(DISTINCT x)
  聚合 agg     : MAX ↔ MIN、SUM ↔ AVG
  排序 ord     : ASC ↔ DESC
  集合 setop   : INTERSECT / UNION / EXCEPT 互换
  取值 val     : 字符串字面值换成该列里出现在问句中的另一取值(问句字面值依据)
  连接 join    : 去掉只在 ON 里出现的连接表(多余连接)
  投影 proj    : 换成同轮其他候选的 SELECT 列表(用户已停投影方向，另列)
判对：原库 EX 先筛，再 TS(train 自造测试库 / dev 官方测试库)。输出每类能改对的轮数、首错轮(IM 相关)与 CoSQL train e328 人工标签的交叉。"""
import json, os, re, sqlite3, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'; os.chdir(REPO)
sys.path.insert(0, 'src/experiments/e331_divergence_repair')
from diag import S, CACHES, labels, ex_orig, metr, load, NP
import sqlglot
from sqlglot import exp

DBP = lambda db: os.path.join(REPO, 'data', 'sparc', 'database', db, db + '.sqlite')
_VC = {}


def colvals(db, tab, col):
    k = (db, tab.lower(), col.lower())
    if k not in _VC:
        try:
            con = sqlite3.connect(f'file:{DBP(db)}?mode=ro', uri=True); con.text_factory = lambda b: b.decode(errors='replace')
            _VC[k] = [r[0] for r in con.execute(f'SELECT DISTINCT "{col}" FROM "{tab}" LIMIT 3000') if isinstance(r[0], str)]; con.close()
        except Exception: _VC[k] = []
    return _VC[k]


def conj(e):
    return list(e.flatten()) if isinstance(e, exp.And) else [e]


def sql_of(t):
    try: return t.sql(dialect='sqlite')
    except Exception: return None


def neighbors(sql, others, q, db):
    """→ [(类型, 新 SQL)]"""
    try: root = sqlglot.parse_one(sql, read='sqlite')
    except Exception: return []
    out = []
    def emit(ty, tree):
        s = sql_of(tree)
        if s and s != sql: out.append((ty, s))
    sel = root if isinstance(root, exp.Select) else root.find(exp.Select)
    # 删条件 / 借条件
    for key in ('where', 'having'):
        node = sel.args.get(key) if sel else None
        if node is None: continue
        cs = conj(node.this)
        for i in range(len(cs)):
            t = root.copy(); s2 = t if isinstance(t, exp.Select) else t.find(exp.Select); rest = [c.copy() for j, c in enumerate(cs) if j != i]
            if rest: s2.set(key, exp.Where(this=exp.and_(*rest)) if key == 'where' else exp.Having(this=exp.and_(*rest)))
            else: s2.set(key, None)
            emit('drop', t)
    if sel is not None:
        mine = {c.sql() for c in conj(sel.args['where'].this)} if sel.args.get('where') else set()
        for o in others:
            try:
                ot = sqlglot.parse_one(o, read='sqlite'); os_ = ot if isinstance(ot, exp.Select) else ot.find(exp.Select)
            except Exception: continue
            if os_ is None or not os_.args.get('where'): continue
            for c in conj(os_.args['where'].this):
                if c.sql() in mine: continue
                t = root.copy(); s2 = t if isinstance(t, exp.Select) else t.find(exp.Select)
                s2.where(c.copy(), append=True, copy=False); emit('borrow', t)
            # 投影
            t = root.copy(); s2 = t if isinstance(t, exp.Select) else t.find(exp.Select)
            s2.set('expressions', [x.copy() for x in os_.expressions]); emit('proj', t)
    # 比较符
    SW = {exp.LT: [exp.LTE, exp.GT], exp.LTE: [exp.LT], exp.GT: [exp.GTE, exp.LT], exp.GTE: [exp.GT]}
    for i, n in enumerate(list(root.find_all(exp.LT, exp.LTE, exp.GT, exp.GTE))):
        for cls in SW[type(n)]:
            t = root.copy(); m = list(t.find_all(exp.LT, exp.LTE, exp.GT, exp.GTE))[i]
            m.replace(cls(this=m.this.copy(), expression=m.expression.copy())); emit('cmp', t)
    # 去重
    for i, s in enumerate(list(root.find_all(exp.Select))):
        t = root.copy(); m = list(t.find_all(exp.Select))[i]
        m.set('distinct', None if m.args.get('distinct') else exp.Distinct()); emit('dist', t)
    for i, n in enumerate(list(root.find_all(exp.Count))):
        t = root.copy(); m = list(t.find_all(exp.Count))[i]
        a = m.this
        if isinstance(a, exp.Distinct): m.set('this', a.expressions[0].copy() if a.expressions else exp.Star())
        elif not isinstance(a, exp.Star): m.set('this', exp.Distinct(expressions=[a.copy()]))
        else: continue
        emit('dist', t)
    # 聚合
    AG = {exp.Max: exp.Min, exp.Min: exp.Max, exp.Sum: exp.Avg, exp.Avg: exp.Sum}
    for i, n in enumerate(list(root.find_all(exp.Max, exp.Min, exp.Sum, exp.Avg))):
        t = root.copy(); m = list(t.find_all(exp.Max, exp.Min, exp.Sum, exp.Avg))[i]
        m.replace(AG[type(m)](this=m.this.copy())); emit('agg', t)
    # 排序
    for i, n in enumerate(list(root.find_all(exp.Ordered))):
        t = root.copy(); m = list(t.find_all(exp.Ordered))[i]; m.set('desc', not m.args.get('desc')); emit('ord', t)
    # 集合
    SO = [exp.Intersect, exp.Union, exp.Except]
    for i, n in enumerate(list(root.find_all(*SO))):
        for cls in SO:
            if isinstance(n, cls): continue
            t = root.copy(); m = list(t.find_all(*SO))[i]
            m.replace(cls(this=m.this.copy(), expression=m.expression.copy(), distinct=True)); emit('setop', t)
    # 取值(问句依据)
    ql = q.lower()
    for i, n in enumerate(list(root.find_all(exp.EQ, exp.Like))):
        lit, col = n.expression, n.this
        if not (isinstance(lit, exp.Literal) and lit.is_string and isinstance(col, exp.Column)): continue
        s0 = n.find_ancestor(exp.Select); al = {}
        for tb in (s0.find_all(exp.Table) if s0 else []): al[(tb.alias_or_name or '').lower()] = tb.name
        tabs = [al[col.table.lower()]] if col.table and col.table.lower() in al else list(dict.fromkeys(al.values()))
        cur = lit.this.strip('%').lower()
        for tab in tabs[:3]:
            for v in colvals(db, tab, col.name):
                vl = v.strip().lower()
                if len(vl) < 2 or vl == cur or vl not in ql: continue
                t = root.copy(); m = list(t.find_all(exp.EQ, exp.Like))[i]
                m.set('expression', exp.Literal.string(v)); emit('val', t)
    # 多余连接
    for i, j in enumerate(list(root.find_all(exp.Join))):
        tb = j.this
        if not isinstance(tb, exp.Table): continue
        nm = (tb.alias_or_name or '').lower()
        t = root.copy(); jj = list(t.find_all(exp.Join))[i]
        on = jj.args.get('on'); jj.pop()
        if any((c.table or '').lower() == nm for c in t.find_all(exp.Column)): continue
        emit('join', t)
    return out


def _nb(a):
    sql, others, q, db = a
    try: return a[:1] + (a[3],), neighbors(sql, list(others), q, db)
    except Exception: return a[:1] + (a[3],), []


TYPES = ['drop', 'borrow', 'cmp', 'dist', 'agg', 'ord', 'setop', 'val', 'join', 'proj']

if __name__ == '__main__':
    lab = json.load(open('src/experiments/e328_im_audit/labels.json'))['none35']
    hdr = [re.match(r'##### \[(\d+)\] did=(\d+) 轮 (\d+)/', l).groups() for l in open('src/experiments/e328_im_audit/no_right.txt') if l.startswith('#####')]
    L328 = {}
    for k, d, i in hdr:
        k = int(k)
        if k <= 35: L328[(d, int(i) - 1)] = 'G' if k in lab['G'] else ('T' if k in lab['T'] else 'C')
    for nm in CACHES:
        T = load(nm); B = [S.select(t, prune=False, use_route=False) for t in T]; ok = [b['ok'] for b in B]
        q, im, D = metr(T, ok)
        first = {d: min(tid for tid, o in v if not o) for d, v in D.items() if not all(o for _, o in v)}
        single = {d for d, v in D.items() if sum(not o for _, o in v) == 1}
        NR = [t for t, o in zip(T, ok) if not o and not any(c['ok'] for c in t['cands'])]
        jobs = []
        for t in NR:
            ss = list(dict.fromkeys(c['sql'] for c in t['cands'] if c['sql']))
            for s in ss: jobs.append((s, tuple(x for x in ss if x != s), t['q'], t['db']))
        with ProcessPoolExecutor(NP) as ex: NB = list(ex.map(_nb, jobs, chunksize=4))
        cand = defaultdict(set)                                  # (did, tid) → {(类型, sql)}
        j = 0
        for t in NR:
            ss = list(dict.fromkeys(c['sql'] for c in t['cands'] if c['sql']))
            for s in ss:
                for ty, ns in NB[j][1]: cand[(t['did'], t['tid'])].add((ty, ns))
                j += 1
        items = {(ns, t['gold'], t['db']) for t in NR for _, ns in cand[(t['did'], t['tid'])]}
        with ProcessPoolExecutor(NP) as ex: EXL = dict(ex.map(ex_orig, sorted(items), chunksize=32))
        TSL = labels(nm, {i for i, v in EXL.items() if v})
        hit = defaultdict(set); nn = Counter()
        for t in NR:
            k = (t['did'], t['tid'])
            for ty, ns in cand[k]:
                nn[ty] += 1
                if TSL.get((ns, t['gold'], t['db'])): hit[ty].add(k)
        nonp = set().union(*[hit[ty] for ty in TYPES if ty != 'proj'])
        allh = nonp | hit['proj']
        f_ = lambda ks: sum(1 for d, tid in ks if first.get(d) == tid)
        s_ = lambda ks: sum(1 for d, tid in ks if first.get(d) == tid and d in single)
        print(f'===== {nm}:错轮 {sum(not o for o in ok)},池内无 TS 正解 {len(NR)}(首错轮 {f_({(t["did"], t["tid"]) for t in NR})},只错这一轮的段 {s_({(t["did"], t["tid"]) for t in NR})});邻居 {sum(nn.values())}', flush=True)
        for ty in TYPES:
            print(f'  {ty:7s} 邻居 {nn[ty]:6d} 能改对轮 {len(hit[ty]):4d}(首错 {f_(hit[ty])},只错一轮段 {s_(hit[ty])})')
        print(f'  非投影合计 {len(nonp)} 轮(首错 {f_(nonp)},只错一轮段 {s_(nonp)} ⇒ IM 上界 +{100*s_(nonp)/len(D):.2f});含投影 {len(allh)}(只错一轮段 {s_(allh)})')
        if nm == 'CoSQL train':
            c = Counter((L328[k], ty) for ty in TYPES for k in hit[ty] if k in L328); cn = Counter((L328[k], 'non') for k in nonp if k in L328)
            print('  e328 人工标签(池无对前 35 例:T 真错 4 / G gold 错 16 / C 习惯 15)命中:' + ' '.join(f'{lb}:非投影 {cn[(lb, "non")]} 投影 {c[(lb, "proj")]}' for lb in 'TGC'), flush=True)
