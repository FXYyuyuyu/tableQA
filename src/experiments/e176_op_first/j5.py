#!/usr/bin/env python3
"""e176 J5:"先定操作"候选的作用面。SQL 成分集合(AST):JOIN / WHERE / GROUP BY / HAVING / ORDER BY / LIMIT / 嵌套子查询 /
NOT IN·NOT EXISTS / 与子查询比较 / EXCEPT / INTERSECT / UNION / 聚合函数种类(不看投影列与取值)。
部署答错的轮中成分集合 ≠ gold 的比例(首轮 / 追问),以及池内是否有链成分集合 = gold;可翻盘带内同样统计。"""
import json, os, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e163_first_error', 'src/experiments/e158_calibration_hints']
import anatomy as A
from blocs import load
from h1_rule import rewrite as h1b
from transform_probe import canon, run
import sqlglot
from sqlglot import exp
from mtsql.data.loader import load_dialogues


def comps(sql):
    try: t = sqlglot.parse_one(sql, read='sqlite')
    except Exception: return None
    if t is None: return None
    c = set()
    if isinstance(t, exp.Except) or t.find(exp.Except): c.add('EXCEPT')
    if isinstance(t, exp.Intersect) or t.find(exp.Intersect): c.add('INTERSECT')
    if isinstance(t, exp.Union) or t.find(exp.Union): c.add('UNION')
    sels = list(t.find_all(exp.Select))
    if len(sels) > 1 and not (c & {'EXCEPT', 'INTERSECT', 'UNION'}): c.add('嵌套子查询')
    for s in sels:
        if s.args.get('joins'): c.add('JOIN')
        if s.args.get('where'): c.add('WHERE')
        if s.args.get('group'): c.add('GROUP BY')
        if s.args.get('having'): c.add('HAVING')
        if s.args.get('order'): c.add('ORDER BY')
        if s.args.get('limit'): c.add('LIMIT')
    if any(isinstance(n.this, exp.In) or isinstance(n.this, exp.Exists) for n in t.find_all(exp.Not)): c.add('NOT IN/EXISTS')
    for cmp_ in (exp.GT, exp.LT, exp.GTE, exp.LTE, exp.EQ):
        for n in t.find_all(cmp_):
            if n.expression is not None and n.expression.find(exp.Select): c.add('与子查询比较')
    for a in t.find_all(exp.AggFunc): c.add(type(a).__name__.upper())
    if any(isinstance(a, exp.Count) and isinstance(a.this, exp.Distinct) for a in t.find_all(exp.Count)): c.add('COUNT DISTINCT')
    return frozenset(c)


def study(name, keys, META, SQL, OKc, FIN, OKfin):
    B = set()
    rows = Counter(); miss = Counter(); extra = Counter()
    for k in keys:
        if OKfin[k]: continue
        g, p = comps(META[k]['gold']), comps(FIN[k])
        if g is None or p is None: continue
        t = '首轮' if k[1] == 0 else '追问'
        rows[(t, 'n')] += 1
        if g != p:
            rows[(t, '成分不同')] += 1
            for x in g - p: miss[x] += 1
            for x in p - g: extra[x] += 1
            if any(comps(SQL[(n, k)]) == g for n in A.NM): rows[(t, '成分不同·池内有链成分对')] += 1
            if any(OKc[(n, k)] for n in A.NM): rows[(t, '成分不同·池内有正解')] += 1
    N = len(keys)
    print(f'\n######## {name}')
    for t in ('首轮', '追问'):
        print(f'  {t}:答错 {rows[(t,"n")]},成分集合 ≠ gold {rows[(t,"成分不同")]}({100*rows[(t,"成分不同")]/max(rows[(t,"n")],1):.0f}%,占全部轮 {100*rows[(t,"成分不同")]/N:.2f}pp);'
              f'其中池内有链成分对 {rows[(t,"成分不同·池内有链成分对")]},池内有正解 {rows[(t,"成分不同·池内有正解")]}')
    print('  部署缺少的成分:' + ' / '.join(f'{a} {b}' for a, b in miss.most_common(10)))
    print('  部署多出的成分:' + ' / '.join(f'{a} {b}' for a, b in extra.most_common(10)))


def main():
    keys, META, SQL, _ = A.load('train'); _, OK, SIG, FORM = load('train')
    mids = json.load(open('src/experiments/e147_train_mirror/mirror_ids.json')); Dt = load_dialogues('sparc', 'train')
    Q = {k: Dt[mids[int(k[0])]]['interaction'][k[1]]['utterance'] for k in keys}
    FIN = {}
    for k in keys:
        g = defaultdict(list)
        for n in A.NM:
            if SIG[(n, k)] is not None: g[SIG[(n, k)]].append(n)
        if not g: FIN[k] = SQL[(A.NM[0], k)]; continue
        best = max(g, key=lambda s: (len(g[s]), -min(A.NM.index(n) for n in g[s])))
        r = max(g[best], key=lambda n: (FORM[(n, k)], -A.NM.index(n)))
        FIN[k] = h1b(SQL[(r, k)], Q[k], True) or SQL[(r, k)]
    jobs = sorted({(FIN[k], META[k]['db']) for k in keys} | {(META[k]['gold'], META[k]['db']) for k in keys})
    with ProcessPoolExecutor(max_workers=20) as ex: RAW = dict(ex.map(run, jobs, chunksize=64))
    def ok(s, k):
        g = RAW[(META[k]['gold'], META[k]['db'])]; r = RAW.get((s, META[k]['db']))
        if r is None or g is None or canon(r) != canon(g): return False
        return canon(r, True) == canon(g, True) if 'order by' in META[k]['gold'].lower() else True
    study('train 镜像部署式答案', keys, META, SQL, OK, FIN, {k: ok(FIN[k], k) for k in keys})
    keys, META, SQL, TSL = A.load('dev')
    from first_error import ts
    R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
    by = defaultdict(dict)
    for r in R: by[int(r['dialog_id'])][r['turn_id']] = r
    lines = [l.rstrip('\n') for l in open('src/experiments/e160_shape_values/out/pred_e160_A.sql', encoding='utf-8')]
    it = iter(lines); FIN = {}
    for i in range(max(by) + 1):
        if i > 0: next(it)
        for j in sorted(by.get(i, {})): FIN[(str(i), j)] = next(it)
    with ProcessPoolExecutor(max_workers=16) as ex:
        OKfin = dict(zip(keys, ex.map(ts, [(FIN[k], META[k]['gold'], META[k]['db']) for k in keys], chunksize=8)))
    study('dev 现役部署', keys, META, SQL, TSL, FIN, OKfin)


if __name__ == '__main__':
    main()
