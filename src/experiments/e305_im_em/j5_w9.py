#!/usr/bin/env python3
"""e305 W9 J5:train(复刻栈提交,自造测试库口径)与 dev(e286 最终提交 = EM6 + H1b 后,官方)上 W9 反连接改写的
开火数、EM 改对 / 改错、TS 改对 / 改错、整段 EM(IM-EM)变化。"""
import json, os, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
sys.path[:0] = [REPO, os.path.join(REPO, 'src'), os.path.join(REPO, 'src/experiments/e305_im_em'), os.path.join(REPO, 'src/experiments/e286_em_select'),
                os.path.join(REPO, 'src/experiments/e291_im_concentration'), os.path.join(REPO, 'src/experiments/e295_dedupe')]
import w9


def emp(a):
    import anatomy as A                                  # e149 的 anatomy(官方解析)
    from eval.evaluation import Evaluator
    s, g, db = a
    try: return a, (bool(Evaluator().eval_exact_match(A.parsed(s, db), A.parsed(g, db))),)
    except Exception: return a, (False,)


def rw(a):
    s, db = a; return a, w9.antijoin(s, db)


def main():
    import j5 as J
    for sp in ('train', 'dev'):
        if sp == 'train':
            import em_class as EC
            S, T = EC.load('train'); rows = [(S.select(t)['sql'], t['gold'], t['db'], t['did']) for t in T]; judge = J.jtrain
        else:
            import conc as C
            sub = [l.rstrip('\n') for l in open(os.path.join(REPO, 'src/experiments/e286_em_select/pred_e286_em6.sql'), encoding='utf-8')]
            it = iter(sub); fin = []
            for i in range(max(C.by) + 1):
                if i > 0: next(it)
                for j in sorted(C.by.get(i, {})): fin.append(next(it))
            from h1_rule import rewrite as h1b
            rows = [(h1b(s, r['question'], True) or s, r['gold'], r['db_id'], str(r['dialog_id'])) for s, r in zip(fin, C.R)]; judge = J.jdev
        with ProcessPoolExecutor(8) as ex: RW = dict(ex.map(rw, sorted({(s, db) for s, g, db, d in rows}), chunksize=8))
        new = [RW[(s, db)] or s for s, g, db, d in rows]
        hit = [i for i, (s, g, db, d) in enumerate(rows) if RW[(s, db)]]
        jobs = [(rows[i][0], rows[i][1], rows[i][2]) for i in hit] + [(new[i], rows[i][1], rows[i][2]) for i in hit]
        with ProcessPoolExecutor(8) as ex:
            E = dict(ex.map(emp, sorted(set(jobs) | {(s, g, db) for s, g, db, d in rows}), chunksize=8))
            TSv = list(ex.map(judge, jobs, chunksize=4))
        n = len(hit)
        ew = sum(E[jobs[n + k]][0] and not E[jobs[k]][0] for k in range(n)); el = sum(E[jobs[k]][0] and not E[jobs[n + k]][0] for k in range(n))
        tw = sum(TSv[n + k] and not TSv[k] for k in range(n)); tl = sum(TSv[k] and not TSv[n + k] for k in range(n))
        D = defaultdict(list)
        for i, r in enumerate(rows): D[r[3]].append(i)
        em0 = [E[(s, g, db)][0] for s, g, db, d in rows]; em1 = list(em0)
        for k, i in enumerate(hit): em1[i] = E[jobs[n + k]][0]
        im0 = sum(all(em0[i] for i in v) for v in D.values()); im1 = sum(all(em1[i] for i in v) for v in D.values())
        print(f'== {sp}:{len(rows)} 轮,W9 开火 {n};EM 改对/改错 {ew}/{el};TS 改对/改错 {tw}/{tl};整段 EM {im0} → {im1}({len(D)} 段)')


def cand_level():
    """候选层面的 J5:所有含反连接的候选,W9 改写后 EM 改对 / 改错、TS 改对 / 改错(train 自造测试库 / dev 官方)。"""
    import j5 as J
    import em_class as EC
    for sp in ('train', 'dev'):
        S, T = EC.load(sp)
        rows = sorted({(c['sql'], t['gold'], t['db']) for t in T for c in t['cands'] if c['sql'] and ('EXISTS' in c['sql'].upper() or 'LEFT JOIN' in c['sql'].upper())})
        with ProcessPoolExecutor(8) as ex: RW = dict(ex.map(rw, sorted({(s, db) for s, g, db in rows}), chunksize=4))
        hit = [(s, RW[(s, db)], g, db) for s, g, db in rows if RW[(s, db)]]
        jobs = [(s, g, db) for s, r, g, db in hit] + [(r, g, db) for s, r, g, db in hit]
        J_ = J.jtrain if sp == 'train' else J.jdev
        with ProcessPoolExecutor(8) as ex: E = list(ex.map(emp, jobs, chunksize=4)); TSv = list(ex.map(J_, jobs, chunksize=4))
        n = len(hit); em = [e[1][0] for e in E]
        print(f'== {sp} 候选层面:含反连接 {len(rows)},W9 可改 {n};EM 改对/改错 {sum(em[n+k] and not em[k] for k in range(n))}/{sum(em[k] and not em[n+k] for k in range(n))};'
              f'TS 改对/改错 {sum(TSv[n+k] and not TSv[k] for k in range(n))}/{sum(TSv[k] and not TSv[n+k] for k in range(n))}')


if __name__ == '__main__':
    cand_level() if len(sys.argv) > 1 and sys.argv[1] == 'cand' else main()
