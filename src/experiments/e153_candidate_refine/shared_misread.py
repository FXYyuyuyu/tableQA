#!/usr/bin/env python3
"""e153-B:多数派错、少数派对的轮上,多数派的"共同误读"是什么(train 镜像,零 GPU;gold 只用于打分)。

对每个"数票选错但池内有人答对"的轮:比较多数派代表 SQL 与一个答对的少数派 SQL,
  - evaluator 部件差分类(投影 / 条件 / 分组排序 / 关键字嵌套 / 部件全对=FROM/JOIN/值 / 多部件);
  - 条件差再细分(sqlglot):多数派少了少数派有的条件 / 多了条件 / 条件不同;
    少的那个条件是否出现在**上一轮被选中的 SQL** 里(= 没继承上一轮条件);
  - 投影差再细分:是否只差 SELECT * / 分组键 / 多一列 id 或名称(= 标注习惯)vs 换了列(= 语义)。
"""
import os, re, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, 'src/experiments/e149_oracle_anatomy')
import anatomy as A
from transform_probe import canon, run
import sqlglot
from sqlglot import exp


def conds(sql):
    """顶层 WHERE 中的原子条件(去表名限定、小写)。"""
    try: t = sqlglot.parse_one(sql, read='sqlite')
    except Exception: return None
    s = t if isinstance(t, exp.Select) else (t.find(exp.Select) if t is not None else None)
    w = s.args.get('where') if s is not None else None
    if w is None: return set()
    out = set()
    def atoms(e):
        if isinstance(e, (exp.And, exp.Or)):
            atoms(e.this); atoms(e.expression)
        elif isinstance(e, exp.Paren): atoms(e.this)
        else:
            e = e.copy()
            for c in e.find_all(exp.Column): c.set('table', None)
            out.add(re.sub(r'\s+', ' ', e.sql(dialect='sqlite').lower().replace('"', "'")))
    atoms(w.this)
    return out


def proj(sql):
    try: t = sqlglot.parse_one(sql, read='sqlite')
    except Exception: return None
    s = t if isinstance(t, exp.Select) else (t.find(exp.Select) if t is not None else None)
    if s is None: return None
    items = []
    for e in s.expressions:
        e = (e.this if isinstance(e, exp.Alias) else e).copy()
        for c in e.find_all(exp.Column): c.set('table', None)
        items.append(e.sql(dialect='sqlite').lower())
    return items


def proj_kind(maj, cor):
    pm, pc = proj(maj), proj(cor)
    if pm is None or pc is None: return '投影·无法解析'
    if ('*' in pm) != ('*' in pc): return '投影·SELECT * 习惯'
    sm, sc = set(pm), set(pc)
    idname = lambda xs: all(re.search(r'(^|_)(id|name|code)$|^name|id$', x) for x in xs)
    if sm > sc: return '投影·多数派多列' + ('(多的是 id/名称)' if idname(sm - sc) else '')
    if sm < sc: return '投影·多数派少列' + ('(少的是 id/名称)' if idname(sc - sm) else '')
    aggm = {x for x in pm if '(' in x}; aggc = {x for x in pc if '(' in x}
    if aggm != aggc and (sm - aggm) == (sc - aggc): return '投影·聚合函数不同'
    return '投影·换列'


def main():
    keys, META, SQL, _ = A.load('train')
    jobs = sorted({(SQL[(n, k)], META[k]['db']) for n in A.NM for k in keys} | {(META[k]['gold'], META[k]['db']) for k in keys})
    with ProcessPoolExecutor(max_workers=20) as ex: RAW = dict(ex.map(run, jobs, chunksize=64))
    CAN = {a: canon(r) for a, r in RAW.items()}

    def ok_s(s, k):
        g = (META[k]['gold'], META[k]['db']); c = CAN.get((s, META[k]['db']))
        if c is None or c != CAN[g]: return False
        return canon(RAW[(s, META[k]['db'])], True) == canon(RAW[g], True) if 'order by' in META[k]['gold'].lower() else True

    def pick(k):
        g = defaultdict(list)
        for n in A.NM:
            c = CAN.get((SQL[(n, k)], META[k]['db']))
            if c is not None: g[c].append(n)
        if not g: return None, 0
        best = max(g, key=lambda c: (len(g[c]), -min(A.NM.index(n) for n in g[c])))
        rep = max(g[best], key=lambda n: (float(A.E.SIGN @ A.E.form(SQL[(n, k)])), -A.NM.index(n)))
        return rep, len(g[best])

    N = len(keys); KS = set(keys); PICK = {k: pick(k) for k in keys}
    miss = [k for k in keys if PICK[k][0] and not ok_s(SQL[(PICK[k][0], k)], k) and any(ok_s(SQL[(n, k)], k) for n in A.NM)]
    print(f'train 镜像 {N} 轮;数票选错但池内有人对 {len(miss)} 轮({100*len(miss)/N:.2f}pp)')
    comp = Counter(); sub = Counter(); ex = defaultdict(list)
    for k in miss:
        maj = SQL[(PICK[k][0], k)]
        cor_n = max((n for n in A.NM if ok_s(SQL[(n, k)], k)), key=lambda n: sum(CAN.get((SQL[(m, k)], META[k]['db'])) == CAN.get((SQL[(n, k)], META[k]['db'])) for m in A.NM))
        cor = SQL[(cor_n, k)]
        f = A.part_f1(maj, cor, META[k]['db'])
        c = A.classify(f) if f is not None else '无法解析'
        comp[c] += 1
        if c in ('只错投影',):
            s = proj_kind(maj, cor)
        elif c in ('只错条件', '多部件'):
            cm, cc = conds(maj), conds(cor)
            if cm is None or cc is None: s = '条件·无法解析'
            else:
                pk = (k[0], k[1] - 1)
                prev = conds(SQL[(PICK[pk][0], pk)]) if pk in KS and PICK[pk][0] else set()
                lost = cc - cm
                if lost and prev and lost & prev: s = '条件·多数派没继承上一轮条件'
                elif lost and not (cm - cc): s = '条件·多数派少条件'
                elif (cm - cc) and not lost: s = '条件·多数派多条件'
                elif lost: s = '条件·条件不同'
                else: s = f'{c}·条件相同(差在别处)'
        else:
            s = c
        sub[s] += 1
        if len(ex[s]) < 2: ex[s].append((k, maj, cor))
    print('\n多数派与答对少数派的部件差:' + ' / '.join(f'{c} {v}({100*v/len(miss):.0f}%)' for c, v in comp.most_common()))
    print('\n细分:')
    for s, v in sub.most_common():
        print(f'  {s:<34}{v:>4}({100*v/len(miss):.0f}%,{100*v/N:.2f}pp)')
        for k, maj, cor in ex[s]:
            print(f'      {k} 多: {maj[:120]}\n             对: {cor[:120]}')


if __name__ == '__main__':
    main()
