#!/usr/bin/env python3
"""e325 步骤 6(零 GPU):CAST 习惯。模型常写 ORDER BY CAST(x AS INTEGER)/MAX(CAST(..)) 等，gold(Spider 系标注)几乎不用 CAST。
规则：去掉候选里所有 CAST(expr AS type) 包装(只剩 expr),R1/R2/R4 之后、投票之前作用于每条候选;复刻栈重投票，两数据集同规则。"""
import json, os, sys, re
from concurrent.futures import ProcessPoolExecutor
import numpy as np
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'; os.chdir(REPO)
sys.path[:0] = [REPO, 'src', 'src/experiments/e273_select_train', 'src/experiments/e316_paper_runs']
import sel as S, p0_core as P
import sqlglot
from sqlglot import exp


def uncast(sql):
    if not re.search(r'\bcast\s*\(', sql or '', re.I): return sql
    try: a = sqlglot.parse_one(sql, read='sqlite')
    except Exception: return sql
    a = a.transform(lambda n: n.this if isinstance(n, exp.Cast) else n)
    return a.sql(dialect='sqlite')


if __name__ == '__main__':
    for name, ds in (('cache_dev_e316cfz', 'CoSQL'), ('cache_dev_e313b', 'SParC')):
        T = json.load(open(f'src/experiments/e273_select_train/{name}.json'))
        gc = sum(bool(re.search(r'\bcast\s*\(', t['gold'], re.I)) for t in T)
        base = np.array([bool(S.select(t, prune=False, use_route=False)['ok']) for t in T])
        ch = {(t['db'], c['sql'], t['gold']) for t in T for c in t['cands'] if c['sql'] and uncast(c['sql']) != c['sql']}
        with ProcessPoolExecutor(16) as ex: OK = dict(zip(ch, ex.map(S.jdev, [(uncast(s), g, db) for db, s, g in ch])))
        fix = brk = 0
        for t in T:
            for c in t['cands']:
                k = (t['db'], c['sql'], t['gold'])
                if k in OK: fix += OK[k] and not c['ok']; brk += c['ok'] and not OK[k]; c['sql'] = uncast(c['sql']); c['ok'] = OK[k]
        new = np.array([bool(S.select(t, prune=False, use_route=False)['ok']) for t in T])
        mb, mn = P.metr(T, base), P.metr(T, new); w = P.wl(T, base, new)
        print(f'== {ds}: gold 含 CAST {gc} 轮;候选含 CAST {len(ch)}(改对 {fix} / 改错 {brk})| ΔQM {mn["QM"]-mb["QM"]:+.2f} ΔIM {mn["IM"]-mb["IM"]:+.2f} 轮 {w[0]}/{w[1]} 段 {w[2]}/{w[3]}')
