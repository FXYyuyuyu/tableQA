#!/usr/bin/env python3
"""e295 用户第 3 点:官方评测删掉 pred 与 gold 的全部 DISTINCT(执行比对与 EM 都是),写不写 DISTINCT 对评测无影响;
真正的重数问题 = 我们用 DISTINCT 表达的去重被抹掉,而 gold 用集合运算 / GROUP BY 的去重不会被抹掉。
J5:复刻栈提交里外层 SELECT DISTINCT(无聚合、无 GROUP BY、无集合运算)改写为 GROUP BY 所选列(评测抹不掉的去重),
报 测试库口径 改对 / 改错 与 EM 改对 / 改错;并按 gold 是否去重(集合运算 / GROUP BY / 只有 DISTINCT / 不去重)分层。train 自造测试库,dev 官方。"""
import json, os, sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
sys.path[:0] = [REPO, os.path.join(REPO, 'src'), os.path.join(REPO, 'src/experiments/e286_em_select'), os.path.join(REPO, 'src/experiments/e163_first_error'),
                os.path.join(REPO, 'src/experiments/e278_train_testsuite'), os.path.join(REPO, 'src/experiments/e149_oracle_anatomy')]
import sqlglot
from sqlglot import exp


def rewrite(sql):
    try: a = sqlglot.parse_one((sql or '').replace('"', "'"), read='sqlite')
    except Exception: return None
    if not isinstance(a, exp.Select) or not a.args.get('distinct') or a.args.get('group'): return None
    if any(e.find(exp.AggFunc) for e in a.expressions): return None
    keys = [e.this if isinstance(e, exp.Alias) else e for e in a.expressions]
    if any(isinstance(k, exp.Star) or (isinstance(k, exp.Column) and isinstance(k.this, exp.Star)) for k in keys): return None
    a.set('distinct', None); a.set('group', exp.Group(expressions=[k.copy() for k in keys]))
    return a.sql(dialect='sqlite')


def gold_kind(g):
    s = ' ' + ' '.join(g.lower().split()) + ' '
    if any(x in s for x in (' intersect ', ' except ', ' union ')): return '集合运算'
    if ' group by ' in s: return 'GROUP BY'
    if ' distinct ' in s: return '只有 DISTINCT'
    return '不去重'


def jtrain(a):
    import tsjudge as TJ
    TJ.SUITE = os.path.join(REPO, 'src/experiments/e278_train_testsuite/suite_train')
    return TJ.judge(a)[1][1]


def jdev(a):
    from first_error import ts
    return bool(ts(a))


def emj(a):
    import anatomy as A
    from eval.evaluation import Evaluator
    s, g, db = a
    try: return bool(Evaluator().eval_exact_match(A.parsed(s, db), A.parsed(g, db)))
    except Exception: return False


def main():
    import em_class as EC
    for sp in ('train', 'dev'):
        S, T = EC.load(sp)
        rows = []
        for t in T:
            ch = S.select(t); r = rewrite(ch['sql'])
            if r: rows.append((ch['sql'], r, t['gold'], t['db']))
        J = jtrain if sp == 'train' else jdev
        jobs = [(s, g, db) for s, r, g, db in rows] + [(r, g, db) for s, r, g, db in rows]
        with ProcessPoolExecutor(20) as ex: OK = list(ex.map(J, jobs, chunksize=4)); EM = list(ex.map(emj, jobs, chunksize=4))
        n = len(rows); c = Counter()
        for i, (s, r, g, db) in enumerate(rows):
            a, b = OK[i], OK[n + i]; ea, eb = EM[i], EM[n + i]; k = gold_kind(g)
            c[(k, 'n')] += 1; c[(k, 'w')] += b and not a; c[(k, 'l')] += a and not b; c[(k, 'ew')] += eb and not ea; c[(k, 'el')] += ea and not eb
        print(f'== {sp}:{len(T)} 轮,提交为外层 DISTINCT 可改写 {n} 轮')
        for k in ('集合运算', 'GROUP BY', '只有 DISTINCT', '不去重'):
            if c[(k, 'n')]: print(f'   gold {k}:{c[(k, "n")]} 轮,TS 改对/改错 {c[(k, "w")]}/{c[(k, "l")]},EM 改对/改错 {c[(k, "ew")]}/{c[(k, "el")]}')
        print(f'   合计 TS {sum(c[(k, "w")] for k in ("集合运算", "GROUP BY", "只有 DISTINCT", "不去重"))}/{sum(c[(k, "l")] for k in ("集合运算", "GROUP BY", "只有 DISTINCT", "不去重"))}')


if __name__ == '__main__':
    main()
