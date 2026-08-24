"""RELIABLE online within-turn oracle (replaces the offline cross-trajectory pool-oracle).

Reads a run's traces where each turn has K temp>0 candidates generated from the SAME committed
history. Reports: primary (temp0) accuracy, within-turn oracle (primary ∪ K candidates), and the
real diversity (distinct SQL / distinct denotation per turn) — the honest test of whether online
temperature sampling provides a candidate space, or whether structured counterfactuals are required.

Usage: PYTHONPATH=src:. python -m mtsql.analysis.online_oracle src/runs/<run>/
"""
import json
import os
import sys
from statistics import mean

from mtsql.common import REPO_ROOT, bootstrap_paths, db_path
from mtsql.execution import executor

CACHE = os.path.join(REPO_ROOT, 'log', 'sparc', 'h2_ts_cache.json')


def ts_ok(pred, gold, db, cache):
    key = f'{db}|{gold}|{pred}'
    if key in cache:
        return cache[key]
    bootstrap_paths()
    from eval.exec_eval import eval_exec_match
    p = os.path.join(REPO_ROOT, 'data', 'sparc', 'database-testsuite', db, db + '.sqlite')
    try:
        r = eval_exec_match(db=p, p_str=pred, g_str=gold, plug_value=False,
                            keep_distinct=False, progress_bar_for_each_datapoint=False) == 1
    except Exception:
        r = False
    cache[key] = r
    return r


def analyze(run_dir, dataset='sparc'):
    cache = json.load(open(CACHE)) if os.path.exists(CACHE) else {}
    n = prim_ok = oracle_ok = 0
    distinct_sql = []; distinct_deno = []
    for line in open(os.path.join(run_dir, 'traces.jsonl'), encoding='utf-8'):
        t = json.loads(line)
        db = t['db_id']; gold = t['gold']
        pool = [t['pred_sql']] + list(t.get('candidates') or [])
        n += 1
        prim_ok += ts_ok(t['pred_sql'], gold, db, cache)
        oracle_ok += any(ts_ok(s, gold, db, cache) for s in pool)
        norm = {' '.join(s.lower().split()) for s in pool}
        distinct_sql.append(len(norm))
        dp = db_path(dataset, db)
        denos = set()
        for s in pool:
            ex = executor.run(s, dp)
            denos.add(executor.denotation_key(ex))
        distinct_deno.append(len(denos))
    json.dump(cache, open(CACHE, 'w'))
    k = len(json.loads(next(open(os.path.join(run_dir, 'traces.jsonl'))).strip()).get('candidates') or []) + 1
    print(f'[online oracle] {run_dir}  turns={n}  pool size≈{k}')
    print(f'  primary (temp0) TS accuracy : {100*prim_ok/n:.1f}%')
    print(f'  within-turn ORACLE (pool)   : {100*oracle_ok/n:.1f}%   (+{100*(oracle_ok-prim_ok)/n:.1f}pp)')
    print(f'  diversity: distinct SQL/turn {mean(distinct_sql):.2f}   distinct denotation/turn {mean(distinct_deno):.2f}  (of ~{k})')
    print(f'  => temperature candidate space: {"REAL" if mean(distinct_deno)>2 else "COLLAPSED (needs structured counterfactuals)"}')


if __name__ == '__main__':
    analyze(sys.argv[1])
