#!/usr/bin/env python3
"""AST 规范形 v2:第 28 节测得"正确候选同 AST 类"只有 66.9%,但拆开看 **49.8% 的差异只是措辞/
列限定/顺序** —— 说明 v1 规范化不够强,不是"正确 SQL 真的有那么多写法"。用户的先验被 v1 的
实现缺陷冤枉了一半。v2 补上 v1 漏掉的等价变换:

  1. **列限定归一**:用 schema 把裸列名 `StuID` 解析到它所属的表 → `student.stuid`
     (v1 只把别名换回表名,`Student.StuID` 与裸 `StuID` 仍是两类)
  2. **WHERE 连接 → JOIN ON**:把 WHERE 里的表间等值条件搬进 JOIN 的 ON,再统一排序
  3. **FROM/JOIN 表顺序归一**:内连接可交换,按表名排序
  4. **ON/WHERE 条件式内部归一**:等值两侧按文本排序(a=b 与 b=a 同类)
  5. **COUNT(*) / COUNT(1) / COUNT(常量)** 归一
  6. 保留 v1 的:别名消除、AND 合取项排序

重测三件事:正确簇内聚度、错误胜出簇能切开的比例、端到端 QM-TS。
"""
import json, os, re, sys
import numpy as np
from collections import defaultdict, Counter
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
sys.path.insert(0, 'src/experiments/e022_constraint_audit')
import sqlglot
from sqlglot import exp
from t2sql import executor
_sv = sys.argv; sys.argv = ['audit.py']
from audit import load_schema  # noqa
sys.argv = _sv
SCH = load_schema('sparc')

R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
NAMES = [c['name'] for c in R[0]['cands']]


def _owner(col, tabs, db):
    """裸列名归属哪张表:在本查询用到的表里唯一含该列者。"""
    tc = SCH.get(db, {}).get('tab_cols', {})
    hit = [t for t in tabs if col in tc.get(t, set())]
    return hit[0] if len(hit) == 1 else None


def ast2(sql, db):
    try:
        t = sqlglot.parse_one(sql, read='sqlite')
    except Exception:
        return 'FAIL:' + re.sub(r'\s+', ' ', (sql or '').strip().lower())
    alias = {}
    tabs = []
    for tb in t.find_all(exp.Table):
        nm = tb.name.lower()
        tabs.append(nm)
        if tb.alias: alias[tb.alias.lower()] = nm
        alias.setdefault(nm, nm)
    # 1+2. 别名换回表名;裸列名按 schema 解析到表
    for col in t.find_all(exp.Column):
        tq = col.args.get('table')
        if tq is not None:
            col.set('table', exp.to_identifier(alias.get(tq.name.lower(), tq.name.lower())))
        else:
            o = _owner(col.name.lower(), tabs, db)
            if o: col.set('table', exp.to_identifier(o))
    for tb in t.find_all(exp.Table):
        tb.set('alias', None)
    # 5. COUNT(*) / COUNT(1) / COUNT(常量) 归一
    for c in t.find_all(exp.Count):
        a = c.this
        if isinstance(a, exp.Literal) or isinstance(a, exp.Star):
            c.set('this', exp.Star())
    # 4. 等值两侧排序
    for eq in t.find_all(exp.EQ):
        try:
            l, r_ = eq.left.sql(dialect='sqlite').lower(), eq.right.sql(dialect='sqlite').lower()
            if l > r_:
                a, b = eq.left, eq.right
                eq.set('this', b); eq.set('expression', a)
        except Exception:
            pass
    # 3+6. WHERE 里的表间等值条件搬进"连接条件池",与 ON 合并后统一排序
    for sel in t.find_all(exp.Select):
        joins = sel.args.get('joins') or []
        onconds = []
        for j in joins:
            if j.args.get('on') is not None:
                def flat_on(n):
                    if isinstance(n, exp.And): flat_on(n.left); flat_on(n.right)
                    else: onconds.append(n)
                flat_on(j.args['on'])
                j.set('on', None)
        w = sel.args.get('where')
        rest = []
        if w is not None:
            conj = []
            def flat(n):
                if isinstance(n, exp.And): flat(n.left); flat(n.right)
                else: conj.append(n)
            flat(w.this)
            for n in conj:
                if isinstance(n, exp.EQ) and isinstance(n.left, exp.Column) \
                        and isinstance(n.right, exp.Column):
                    onconds.append(n)
                else:
                    rest.append(n)
        # 表顺序归一(内连接可交换)
        # 2026-09-14 修正:sqlglot 30.11(本环境 6/22 起)键名为 from_,只取 'from' 会静默得到 None,
        # FROM 表不参与表顺序归一(21.3% 候选规范形受影响)。此前基于 v2 的数字须以修正后重跑为准。
        frm = sel.args.get('from') or sel.args.get('from_')
        names = []
        if frm is not None and isinstance(frm.this, exp.Table): names.append(frm.this.name.lower())
        for j in joins:
            if isinstance(j.this, exp.Table): names.append(j.this.name.lower())
        if len(names) == len(set(names)) and len(names) > 1 and \
           all(j.args.get('side') in (None, '') for j in joins):
            order = sorted(range(len(names)), key=lambda k: names[k])
            allt = ([frm.this] if frm is not None else []) + [j.this for j in joins]
            newt = [allt[k] for k in order]
            if frm is not None: frm.set('this', newt[0])
            for j, tb in zip(joins, newt[1:]): j.set('this', tb)
        # 连接条件统一挂到最后一个 join 的 ON,排序
        onconds.sort(key=lambda n: n.sql(dialect='sqlite').lower())
        if joins and onconds:
            cur = onconds[0]
            for n in onconds[1:]: cur = exp.And(this=cur, expression=n)
            joins[-1].set('on', cur)
        elif onconds:
            rest = onconds + rest
        rest.sort(key=lambda n: n.sql(dialect='sqlite').lower())
        if rest:
            cur = rest[0]
            for n in rest[1:]: cur = exp.And(this=cur, expression=n)
            if w is None:
                sel.set('where', exp.Where(this=cur))
            else:
                w.set('this', cur)
        elif w is not None:
            sel.set('where', None)
    try:
        s = t.sql(dialect='sqlite', normalize=True, comments=False)
    except Exception:
        s = t.sql()
    return re.sub(r'\s+', ' ', s.strip().lower())


def ast1(sql, db):
    try: t = sqlglot.parse_one(sql, read='sqlite')
    except Exception: return 'FAIL:' + re.sub(r'\s+', ' ', (sql or '').strip().lower())
    alias = {}
    for tb in t.find_all(exp.Table):
        if tb.alias: alias[tb.alias.lower()] = tb.name.lower()
    for col in t.find_all(exp.Column):
        tq = col.args.get('table')
        if tq is not None:
            col.set('table', exp.to_identifier(alias.get(tq.name.lower(), tq.name.lower())))
    for tb in t.find_all(exp.Table): tb.set('alias', None)
    for w in list(t.find_all(exp.Where)):
        conj = []
        def flat(n):
            if isinstance(n, exp.And): flat(n.left); flat(n.right)
            else: conj.append(n)
        flat(w.this)
        if len(conj) > 1:
            conj.sort(key=lambda n: n.sql(dialect='sqlite').lower())
            cur = conj[0]
            for n in conj[1:]: cur = exp.And(this=cur, expression=n)
            w.set('this', cur)
    try: s = t.sql(dialect='sqlite', normalize=True, comments=False)
    except Exception: s = t.sql()
    return re.sub(r'\s+', ' ', s.strip().lower())


for r in R:
    for c in r['cands']:
        c['ast1'] = ast1(c['sql'] or '', r['db_id'])
        c['ast2'] = ast2(c['sql'] or '', r['db_id'])

print('=== 正确簇内聚度 / 错误胜出簇切开率:v1 vs v2 ===')
coh = defaultdict(list); split = defaultdict(list)
for r in R:
    g = defaultdict(list)
    for i, c in enumerate(r['cands']):
        if c['sig'] is not None: g[c['sig']].append(i)
    cor = [i for i in range(8) if r['cands'][i]['ts']]
    if len(cor) >= 2:
        coh['执行签名'].append(len({r['cands'][i]['sig'] for i in cor}) == 1)
        for k in ('ast1', 'ast2'): coh[k].append(len({r['cands'][i][k] for i in cor}) == 1)
    if g:
        top = g[max(g, key=lambda s: (len(g[s]), -min(g[s])))]
        if len(top) >= 2 and not any(r['cands'][i]['ts'] for i in top) and cor:
            for k in ('ast1', 'ast2'): split[k].append(len({r['cands'][i][k] for i in top}))
print(f'  {"关系":10s} {"正确簇内聚度%":>13s} {"错误胜出簇类数":>14s} {"能切开%":>9s}')
print(f'  {"执行签名":10s} {100*np.mean(coh["执行签名"]):13.1f} {1.00:14.2f} {0.0:9.1f}')
for k, nm in (('ast1', 'AST v1'), ('ast2', 'AST v2')):
    print(f'  {nm:10s} {100*np.mean(coh[k]):13.1f} {np.mean(split[k]):14.2f} '
          f'{100*np.mean([x > 1 for x in split[k]]):9.1f}')

# 端到端
SIGN = np.array([-1, 1, 1, -1, -1, 1], float); _C = {}
def colnames(sql, db):
    k = (db, sql)
    if k not in _C:
        e = executor.run(sql or '', db); _C[k] = None if e.status != 'ok' else tuple(c.lower() for c in e.columns)
    return _C[k]
def form(s):
    s = ' ' + re.sub(r'\s+', ' ', (s or '').strip().lower()) + ' '
    return np.array([int(s.count('select') > 1), int('distinct' in s), int(s.count(' join ') >= 2),
                     int(bool(re.search(r'\bgroup by\b', s))),
                     int(bool(re.search(r'\b(count|sum|avg|min|max)\s*\(', s))),
                     int(bool(re.search(r'\bas t\d\b', s)))], float)
def rep(mem, r):
    if len(mem) < 2: return min(mem)
    db = r['db_id']; C = {i: colnames(r['cands'][i]['sql'], db) for i in mem}
    lv = [i for i in mem if C[i] is not None]
    if len(lv) >= 2:
        cc = Counter(C[i] for i in lv)
        lv = [i for i in lv if C[i] == max(cc.items(), key=lambda kv: kv[1])[0]]
    else: lv = mem
    return max(lv, key=lambda i: (float(SIGN @ form(r['cands'][i]['sql'])), -i))
def run(mode, key=None):
    out = []
    for r in R:
        g = defaultdict(list)
        for i in range(8):
            c = r['cands'][i]
            if c['sig'] is None: continue
            g[c['sig'] if mode == 'sig' else
              ((c['sig'], c[key]) if mode == 'joint' else c[key])].append(i)
        if not g: out.append(r['cands'][0]['ts']); continue
        if mode == 'nderiv':
            sc = lambda s: (len({r['cands'][i][key] for i in g[s]}), len(g[s]), -min(g[s]))
        else:
            sc = lambda s: (len(g[s]), -min(g[s]))
        out.append(r['cands'][rep(g[max(g, key=sc)], r)]['ts'])
    return np.array(out, int)
base = run('sig')
print(f'\n=== 端到端(基线 {100*base.mean():.2f})===')
for mode, nm in (('key', '单独作等价关系'), ('joint', '执行签名 ∧'), ('nderiv', '票数=不同推导路径数')):
    for k, kn in (('ast1', 'AST v1'), ('ast2', 'AST v2')):
        v = run(mode, k)
        w = int(((v == 1) & (base == 0)).sum()); l = int(((v == 0) & (base == 1)).sum())
        print(f'  {nm:20s} {kn:8s} QM-TS {100*v.mean():6.2f} (Δ{100*(v.mean()-base.mean()):+5.2f}) '
              f'赢{w:3d}/输{l:3d} χ²={(w-l)**2/max(w+l,1):5.2f}')
