#!/usr/bin/env python3
"""e305 W7 候选层面 J5(e248 只在提交层面测过、作用面过小):非 DISTINCT 的 COUNT(列) → COUNT(*)(无外连接、原库结果不变才改)。
所有含 COUNT(列) 的候选:EM 改对 / 改错、TS 改对 / 改错(train 自造测试库 / dev 官方)。"""
import os, re, sys
from concurrent.futures import ProcessPoolExecutor
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
sys.path[:0] = [REPO, os.path.join(REPO, 'src'), os.path.join(REPO, 'src/experiments/e305_im_em'), os.path.join(REPO, 'src/experiments/e286_em_select'),
                os.path.join(REPO, 'src/experiments/e295_dedupe'), os.path.join(REPO, 'src/experiments/e143_em_diagnosis')]
import sqlglot
from sqlglot import exp
import j5_w9 as JW


def w7(a):
    sql, db = a
    try:
        t = sqlglot.parse_one((sql or '').replace('"', "'"), read='sqlite'); hit = False
        for s in t.find_all(exp.Select):
            if any((j.args.get('side') or '').upper() in ('LEFT', 'RIGHT', 'FULL') for j in (s.args.get('joins') or [])): continue
            for c in s.find_all(exp.Count):
                if c.find_ancestor(exp.Select) is s and isinstance(c.this, exp.Column) and not isinstance(c.this.this, exp.Star):
                    c.set('this', exp.Star()); hit = True
        if not hit: return a, None
        import normalize as N
        r = re.sub(r'(?i)\bNOT\s+([\w\.]+)\s+(IN|LIKE)\b', r'\1 NOT \2', t.sql(dialect='sqlite'))
        return a, (r if N.parses(r, db) and N.same_result(sql, r, db) else None)
    except Exception: return a, None


def main():
    import j5 as J
    import em_class as EC
    for sp in ('train', 'dev'):
        S, T = EC.load(sp)
        rows = sorted({(c['sql'], t['gold'], t['db']) for t in T for c in t['cands'] if c['sql'] and re.search(r'(?i)count\s*\(\s*(?!\*|distinct)', c['sql'])})
        with ProcessPoolExecutor(8) as ex: RW = dict(ex.map(w7, sorted({(s, db) for s, g, db in rows}), chunksize=4))
        hit = [(s, RW[(s, db)], g, db) for s, g, db in rows if RW[(s, db)]]
        jobs = [(s, g, db) for s, r, g, db in hit] + [(r, g, db) for s, r, g, db in hit]
        J_ = J.jtrain if sp == 'train' else J.jdev
        with ProcessPoolExecutor(8) as ex: E = list(ex.map(JW.emp, jobs, chunksize=4)); TSv = list(ex.map(J_, jobs, chunksize=4))
        n = len(hit); em = [e[1][0] for e in E]
        print(f'== {sp} 候选层面:含 COUNT(列) {len(rows)},W7 可改 {n};EM 改对/改错 {sum(em[n+k] and not em[k] for k in range(n))}/{sum(em[k] and not em[n+k] for k in range(n))};'
              f'TS 改对/改错 {sum(TSv[n+k] and not TSv[k] for k in range(n))}/{sum(TSv[k] and not TSv[n+k] for k in range(n))}', flush=True)


if __name__ == '__main__':
    main()
