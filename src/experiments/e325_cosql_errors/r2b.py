#!/usr/bin/env python3
"""e325 步骤 4(零 GPU):R2b 取值精确化。R2 的取值域对库值做了 strip()+lower(),所以 ' CVO'(库值带前导空格)、'Gonzalo Higuaín '(尾随空格)、
'unknown' vs 'Unknown'(SQLite = 区分大小写)都被判为"在域内"而不修。R2b:字符串字面值在同名列的原始库值里不存在、
但忽略空白与大小写后恰好对应唯一原始库值时，替换为该原始值。作用在 R1/R2/R4 之后的候选上，重投票(复刻栈),报 QM/IM 与赢输。"""
import json, os, sys, sqlite3
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'; os.chdir(REPO)
sys.path[:0] = [REPO, 'src', 'src/experiments/e273_select_train', 'src/experiments/e316_paper_runs']
import sel as S, p0_core as P
import sqlglot
from sqlglot import exp
_D = {}


def dom(db):
    if db not in _D:
        d = defaultdict(lambda: defaultdict(set))
        con = sqlite3.connect(S.DBP(db)); con.text_factory = lambda b: str(b, 'utf-8', 'ignore')
        for (tab,) in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall():
            try:
                for col in [r[1] for r in con.execute(f'PRAGMA table_info("{tab}")').fetchall()]:
                    for (v,) in con.execute(f'SELECT DISTINCT "{col}" FROM "{tab}" LIMIT 5000').fetchall():
                        if isinstance(v, str): d[col.lower()][(v if os.environ.get('R2B_MODE') == 'case' else ' '.join(v.split())).lower()].add(v)
            except Exception: pass
        con.close(); _D[db] = d
    return _D[db]


def r2b(sql, db):
    try: a = sqlglot.parse_one(sql, read='sqlite')
    except Exception: return sql
    d = dom(db); n = 0
    for node in list(a.find_all(exp.EQ, exp.NEQ, exp.In)):
        col = node.this if isinstance(node.this, exp.Column) else (node.expression if isinstance(node, (exp.EQ, exp.NEQ)) and isinstance(node.expression, exp.Column) else None)
        if col is None: continue
        lits = node.expressions if isinstance(node, exp.In) else [x for x in (node.this, node.expression) if isinstance(x, exp.Literal)]
        m = d.get((col.name or '').lower())
        if not m: continue
        raw = set().union(*m.values())
        for l in lits:
            if not (isinstance(l, exp.Literal) and l.is_string) or l.this in raw: continue
            c = m.get((l.this if os.environ.get('R2B_MODE') == 'case' else ' '.join(l.this.split())).lower())
            if c and len(c) == 1: l.set('this', next(iter(c))); n += 1
    return a.sql(dialect='sqlite') if n else sql


def job(a): sql, db = a; return a, r2b(sql, db)


if __name__ == '__main__':
    for name, ds in (('cache_dev_e316cfz', 'CoSQL'), ('cache_dev_e313b', 'SParC')):
        T = json.load(open(f'src/experiments/e273_select_train/{name}.json'))
        base = np.array([bool(S.select(t, prune=False, use_route=False)['ok']) for t in T])
        jobs = sorted({(c['sql'], t['db']) for t in T for c in t['cands'] if c['sql']})
        with ProcessPoolExecutor(16) as ex: NEW = dict(ex.map(job, jobs, chunksize=32))
        ch = {(t['db'], c['sql'], t['gold']) for t in T for c in t['cands'] if c['sql'] and NEW[(c['sql'], t['db'])] != c['sql']}
        with ProcessPoolExecutor(16) as ex: OK = dict(zip(ch, ex.map(S.jdev, [(NEW[(s, db)], g, db) for db, s, g in ch])))
        nchg = 0; fix = 0; brk = 0
        for t in T:
            for c in t['cands']:
                k = (t['db'], c['sql'], t['gold'])
                if k in ch:
                    nchg += 1; o = OK[k]; fix += o and not c['ok']; brk += c['ok'] and not o
                    c['sql'] = NEW[(c['sql'], t['db'])]; c['ok'] = o
        S._E.clear() if hasattr(S, '_E') else None
        new = np.array([bool(S.select(t, prune=False, use_route=False)['ok']) for t in T])
        mb, mn = P.metr(T, base), P.metr(T, new); w = P.wl(T, base, new)
        print(f'== {ds}: 改写候选 {nchg}(改对 {fix} / 改错 {brk})| {P.fmt(mb)} → {P.fmt(mn)} | ΔQM {mn["QM"]-mb["QM"]:+.2f} ΔIM {mn["IM"]-mb["IM"]:+.2f} 轮 {w[0]}/{w[1]} 段 {w[2]}/{w[3]}')
