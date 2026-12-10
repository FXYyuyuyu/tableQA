#!/usr/bin/env python3
"""e193 补:官方评测删 DISTINCT(预测与 gold 两边,含 COUNT(DISTINCT))后的判对口径;两划分统一用它重算近平票 W:L 与库级抽样。"""
import os, random, sys
import numpy as np
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e187_answer_type', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e164_flip_band',
                'src/experiments/e147_train_mirror', 'src/experiments/e184_sync_gate', 'src/experiments/e193_baserate']
from upper import load
from transform_probe import run, canon
import importlib.util as _iu
_sp = _iu.spec_from_file_location('e193diag', 'src/experiments/e193_baserate/diag.py'); _m = _iu.module_from_spec(_sp); _sp.loader.exec_module(_m)
pairs, wl = _m.pairs, _m.wl
import sqlglot
from sqlglot import exp


def strip_distinct(sql):
    try: t = sqlglot.parse_one(sql or '', read='sqlite')
    except Exception: return sql
    if t is None: return sql
    for s in t.find_all(exp.Select):
        if s.args.get('distinct'): s.set('distinct', None)
    t = t.transform(lambda n: (n.expressions[0] if len(n.expressions) == 1 else exp.Tuple(expressions=n.expressions)) if isinstance(n, exp.Distinct) else n)
    try: return t.sql(dialect='sqlite')
    except Exception: return sql


def job(a):
    sql, db = a; return a, run((strip_distinct(sql), db))[1]


def main():
    D = {}
    for split in ('train', 'dev'):
        keys, OK, SIG, FORM, META, SQ, pool = load(split)
        jobs = sorted({(SQ[(n, k)], META[k]['db']) for n in pool for k in keys} | {(META[k]['gold'], META[k]['db']) for k in keys})
        with ProcessPoolExecutor(max_workers=24) as ex: R = {a: (canon(r) if r is not None else None) for a, r in ex.map(job, jobs, chunksize=64)}
        ND = {(n, k): (lambda p, g: p is not None and g is not None and p == g)(R[(SQ[(n, k)], META[k]['db'])], R[(META[k]['gold'], META[k]['db'])])
              for n in pool for k in keys}
        D[split] = (keys, OK, SIG, FORM, META, pool, ND)
        ag = np.mean([OK[(n, k)] == ND[(n, k)] for n in pool for k in keys])
        s = []
        for g in (1, 2):
            W, L = wl(pairs(keys, OK, SIG, FORM, pool, g, lambda n, k: ND[(n, k)])); s.append(f'≤{g}: {W}:{L}({100*W/max(W+L,1):.0f}%)')
        print(f'{split} 删 DISTINCT 口径  ' + '  '.join(s) + f'   与官方口径标签一致 {100*ag:.1f}%;单链 ' +
              ' '.join(f'{n[:4]} {100*np.mean([ND[(n, k)] for k in keys]):.1f}' for n in pool))
    keys, OK, SIG, FORM, META, pool, ND = D['dev']
    Wd, Ld = wl(pairs(keys, OK, SIG, FORM, pool, 1, lambda n, k: ND[(n, k)])); rd = Wd / max(Wd + Ld, 1); ndb = len({META[k]['db'] for k in keys})
    keys, OK, SIG, FORM, META, pool, ND = D['train']
    pt = pairs(keys, OK, SIG, FORM, pool, 1, lambda n, k: ND[(n, k)])
    byd = defaultdict(list)
    for p in pt: byd[META[p['k']]['db']].append(p)
    dbs = sorted({META[k]['db'] for k in keys}); rng = random.Random(0); rs = []
    for _ in range(2000):
        W, L = wl([p for db in rng.sample(dbs, ndb) for p in byd[db]])
        if W + L: rs.append(W / (W + L))
    rs = np.array(rs)
    print(f'库级抽样(删 DISTINCT 口径,票差 ≤1):dev W 占比 {100*rd:.0f}%;train 抽 {ndb} 库 中位 {100*np.median(rs):.0f}%,5–95% [{100*np.percentile(rs,5):.0f}, {100*np.percentile(rs,95):.0f}],≤dev {100*np.mean(rs <= rd):.1f}%')


if __name__ == '__main__':
    main()
