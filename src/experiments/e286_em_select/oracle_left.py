#!/usr/bin/env python3
"""e286 剩余空间:稳健子簇内(与现役代表推理时副本同结果的成员)有 EM 正确成员的轮 —— 现役代表 / e286 写法多数 是否选中;
未选中时,EM 正确成员与所选成员的写法差异(官方 partial match 不一致的成分 + 连接数差 / COUNT 写法 / 嵌套差)。train 与 dev。"""
import json, os, re, sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
sys.path[:0] = [REPO, os.path.join(REPO, 'src'), os.path.join(REPO, 'src/experiments/e273_select_train'), os.path.join(REPO, 'src/experiments/e149_oracle_anatomy'),
                os.path.join(REPO, 'src/experiments/e280_subcluster'), os.path.join(REPO, 'src/experiments/e278_train_testsuite'), os.path.join(REPO, 'src/experiments/e286_em_select')]


def emj(a):
    import anatomy as A
    from eval.evaluation import Evaluator
    s1, s2, db = a
    try: return a, bool(Evaluator().eval_exact_match(A.parsed(s1, db), A.parsed(s2, db)))
    except Exception: return a, False


def fdiff(a, b):
    f = lambda s: (s.lower().count(' join '), s.lower().count('select'), 'count(*)' in s.lower().replace(' ', ''), bool(re.search(r'\b(intersect|except|union)\b', s.lower())),
                   'distinct' in s.lower(), bool(re.search(r'\border by\b', s.lower())) and 'limit' in s.lower(), bool(re.search(r'\b(max|min)\s*\(', s.lower())))
    nm = ['连接数', '查询层数', 'COUNT(*)', '集合运算', 'DISTINCT', 'ORDER+LIMIT', 'MAX/MIN']
    fa, fb = f(a), f(b)
    return [f'{n}:{x}→{y}' for n, x, y in zip(nm, fa, fb) if x != y] or ['其他']


def main():
    import em_class as EC
    import j5 as SUB
    for sp in ('train', 'dev'):
        S, T = EC.load(sp)
        plan = []
        for qi, t in enumerate(T):
            info = {}; ch = S.select(t, info=info); mem = None
            if 'win' in info:
                cands = [dict(c) for c in t['cands']]
                if t.get('route') and t['route']['sql']: cands[0] = dict(t['route'], slot=0)
                mem = [cands[j] for j in info['groups'][info['win']]]
                if len({m['sql'] for m in mem}) < 2: mem = None
            plan.append((ch, mem))
        jobs = [(qi, T[qi]['db'], sorted({m['sql'] for m in mem}), [c['sql'] for c in T[qi]['cands'] if c['sql']]) for qi, (ch, mem) in enumerate(plan) if mem]
        with ProcessPoolExecutor(20) as ex: SIG = dict(ex.map(SUB.work, jobs, chunksize=2))
        gj = sorted({(m['sql'], T[qi]['gold'], T[qi]['db']) for qi, (ch, mem) in enumerate(plan) if mem for m in mem})
        with ProcessPoolExecutor(20) as ex: GE = dict(ex.map(emj, gj, chunksize=16))
        c = Counter(); dk = Counter()
        for qi, (ch, mem) in enumerate(plan):
            if not mem: continue
            t = T[qi]; rob = [m for m in mem if SIG[qi].get(m['sql']) == SIG[qi].get(ch['sql'])]
            emok = [m for m in rob if GE[(m['sql'], t['gold'], t['db'])]]
            if not emok: continue
            c['稳健子簇内有 EM 正确成员'] += 1
            if GE[(ch['sql'], t['gold'], t['db'])]: c['现役代表已 EM 对'] += 1; continue
            c['现役代表 EM 错'] += 1
            for d in fdiff(ch['sql'], emok[0]['sql']): dk[d] += 1
        print(f'== {sp}:' + ', '.join(f'{k} {v}' for k, v in c.items()))
        print('   现役(EM 错)→ EM 正确成员 的写法差:', dict(dk.most_common(12)), flush=True)


if __name__ == '__main__':
    main()
