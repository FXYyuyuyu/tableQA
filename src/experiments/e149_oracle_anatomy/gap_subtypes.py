#!/usr/bin/env python3
"""e149-B:全错轮两大缺口类的子类型(零模型调用)。

只错投影:最接近候选与 gold 的 SELECT 差在哪——多列 / 少列 / 换列(同表 id↔名称 等)/ 聚合写法 / DISTINCT;
         以及执行层面:gold 的每一列能否在该候选的结果列里找到(= "只要裁剪/重排投影就能对")。
部件全对(FROM/JOIN/值):Spider 部件比较不看取值,故再拆——取值不同(大小写/空白 vs 真不同)/ 用表不同 / 其它。
都只用于诊断;gold 不进入任何候选。
"""
import json, os, re, sys
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import anatomy as A
import sqlglot
from sqlglot import exp


def ast(sql):
    try: return sqlglot.parse_one(sql, read='sqlite')
    except Exception: return None


def sel_items(t):
    """顶层 SELECT 的投影项,去表名限定、去别名、小写。"""
    s = t if isinstance(t, exp.Select) else t.find(exp.Select)
    if s is None: return []
    out = []
    for e in s.expressions:
        e = e.this if isinstance(e, exp.Alias) else e
        e = e.copy()
        for c in e.find_all(exp.Column): c.set('table', None)
        out.append(e.sql(dialect='sqlite').lower().replace('"', '').replace('`', ''))
    return out


def distinct_of(t):
    s = t if isinstance(t, exp.Select) else t.find(exp.Select)
    return bool(s and s.args.get('distinct'))


def tables(t):
    return {x.name.lower() for x in t.find_all(exp.Table)}


def literals(t):
    return {str(x.this) for x in t.find_all(exp.Literal)}


def proj_subtype(c, g):
    tc, tg = ast(c), ast(g)
    if tc is None or tg is None: return '无法解析'
    sc, sg = sel_items(tc), sel_items(tg)
    agg = lambda xs: {re.sub(r'\(.*\)', '()', x) for x in xs if re.match(r'(count|sum|avg|min|max)\(', x)}
    if set(sc) == set(sg): return 'DISTINCT/次序' if distinct_of(tc) != distinct_of(tg) else '同列(其它)'
    if set(sg) < set(sc): return f'多列(候选多出 {len(set(sc)-set(sg))} 列)'
    if set(sc) < set(sg): return f'少列(候选少 {len(set(sg)-set(sc))} 列)'
    if agg(sc) != agg(sg) or any(x.startswith('count') for x in sc + sg) and set(sc) != set(sg) and len(sc) == len(sg):
        if any('(' in x for x in sc + sg): return '聚合写法不同(count(*)↔count(distinct)/sum↔count …)'
    if len(sc) == len(sg): return '同列数·换列(如 id↔名称)'
    return '列数不同且换列'


def exec_cols(sql, db):
    e = A.E.executor.run(sql or '', db)
    if e.status != 'ok': return None
    rows = [tuple(r) for r in e.rows]
    if not rows: return []
    return [sorted(map(repr, col)) for col in zip(*rows)]


def trimmable(c, g, db):
    """gold 的每一列都能在候选结果里找到同多重集的列 ⇒ 只需裁剪 / 重排投影。"""
    cc, gc = exec_cols(c, db), exec_cols(g, db)
    if cc is None or gc is None or not gc: return False
    pool = list(cc)
    for col in gc:
        if col in pool: pool.remove(col)
        else: return False
    return True


def val_subtype(c, g):
    tc, tg = ast(c), ast(g)
    if tc is None or tg is None: return '无法解析'
    lc, lg = literals(tc), literals(tg)
    if tables(tc) != tables(tg): return '用表不同(多表/少表/换表)'
    if lc != lg:
        if {x.lower().strip() for x in lc} == {x.lower().strip() for x in lg}: return '取值仅大小写/空白不同'
        return '取值不同(值本身/数值/多一个条件值)'
    return '表与取值都同(JOIN 条件 / 运算符 / LIMIT 值等)'


def main():
    for split in ('train', 'dev'):
        D = A.analyse(split)
        A.report.__globals__['print'] = lambda *a, **k: None            # 只借用 report 算 near / aw,不重复打印
        A.report(split, D)
        del A.report.__globals__['print']
        near, aw, SQL, META, OK = D['near'], D['aw'], D['SQL'], D['META'], D['OK']
        N = D['N']

        def closest(k):
            best, bn = None, None
            for n in A.NM:
                f = A.part_f1(SQL[(n, k)], META[k]['gold'], META[k]['db'])
                if f is not None and (best is None or sum(f.values()) > sum(best.values())): best, bn = f, n
            return bn

        print(f'\n=========== {split}(全错 {len(aw)} 轮 / {N})===========')
        star = [k for k in aw if re.match(r'\s*select\s+\*\s+from', META[k]['gold'], re.I)]
        print(f'gold 为 SELECT * 的全错轮 {len(star)}({100*len(star)/N:.1f}pp);其中被归为只错投影 {sum(near[k]=="只错投影" for k in star)}')
        P = [k for k in aw if near[k] == '只错投影']
        sub = Counter(); trim = 0; ex = {}
        for k in P:
            n = closest(k); c, g, db = SQL[(n, k)], META[k]['gold'], META[k]['db']
            s = proj_subtype(c, g); sub[s] += 1; ex.setdefault(s, (c, g))
            anytrim = any(trimmable(SQL[(m, k)], g, db) for m in A.NM)
            trim += anytrim
        print(f'只错投影 {len(P)} 轮({100*len(P)/N:.1f}pp):')
        for s, v in sub.most_common():
            print(f'  {s:<46}{v:>4}({100*v/len(P):.0f}%)')
            print(f'      候选: {ex[s][0][:130]}\n      gold: {ex[s][1][:130]}')
        print(f'  ⇒ gold 的每列都能在**某条候选**结果里找到(只需裁剪/重排投影) {trim}/{len(P)}({100*trim/max(len(P),1):.0f}%)')

        V = [k for k in aw if near[k] == '部件全对(FROM/JOIN/值)']
        sub = Counter(); ex = {}
        for k in V:
            n = closest(k); c, g = SQL[(n, k)], META[k]['gold']
            s = val_subtype(c, g); sub[s] += 1; ex.setdefault(s, (c, g))
        print(f'\n部件全对(FROM/JOIN/值) {len(V)} 轮({100*len(V)/N:.1f}pp):')
        for s, v in sub.most_common():
            print(f'  {s:<46}{v:>4}({100*v/len(V):.0f}%)')
            print(f'      候选: {ex[s][0][:130]}\n      gold: {ex[s][1][:130]}')


if __name__ == '__main__':
    main()
