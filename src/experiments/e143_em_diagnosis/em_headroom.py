#!/usr/bin/env python3
"""e143-d:簇内代表选择的 EM 头寸 —— 提交 SQL EM 错,但同一执行簇里有 EM 对的候选?"""
import json, os, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src'); sys.path.insert(0, 'src/experiments/e112_single_decision')
from mtsql.common import bootstrap_paths, dataset_dir; bootstrap_paths()
import ev as E
from eval.evaluation import Evaluator, build_valid_col_units, rebuild_sql_val, rebuild_sql_col, build_foreign_key_map_from_json
from eval.process_sql import get_schema, Schema, get_sql
CH = json.load(open('src/experiments/reserve_pool/chan_eval.json', encoding='utf-8'))
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
N = len(R)
S = '/tmp/claude-1008/-data-fxy-workspace-text2sql-multiturn-GPT/a298f15e-510b-4d56-90af-0f2b87b1e008/scratchpad/e112'
pred = [l.strip() for blk in open(f'{S}/pred_e141p_X.sql', encoding='utf-8').read().split('\n\n') for l in blk.strip().split('\n') if l.strip()]
POOL = ['e139_e055fp', 'e139_plan2', 'e139_edit', 'e138a_full_hist', 'e139_e005', 'e139_e007', 'e141_chainrw_rwdemos', 'e137_bi_compedit']
sql = lambda k, t: CH[k]['sql'].get(str(t), '') or ''
ts = lambda k, t: bool(CH[k]['ts'].get(str(t), False))
DD = dataset_dir('sparc'); KM = build_foreign_key_map_from_json(os.path.join(DD, 'tables.json')); EVA = Evaluator(); SCH = {}
def em(s, t):
    db = R[t]['db_id']
    if db not in SCH: SCH[db] = Schema(get_schema(os.path.join(DD, 'database', db, db + '.sqlite')))
    sc = SCH[db]
    try:
        g = get_sql(sc, R[t]['gold']); p = get_sql(sc, s)
    except Exception: return False
    g = rebuild_sql_col(build_valid_col_units(g['from']['table_units'], sc), rebuild_sql_val(g), KM[db])
    p = rebuild_sql_col(build_valid_col_units(p['from']['table_units'], sc), rebuild_sql_val(p), KM[db])
    return bool(EVA.eval_exact_match(p, g))
def sj(a):
    s, db = a
    e = E.executor.run(s or '', db)
    if e.status != 'ok': return a, None
    return a, (tuple(sorted(map(tuple, e.rows), key=repr)), len(e.columns))
jobs = sorted({(sql(k, t), R[t]['db_id']) for k in POOL for t in range(N)} | {(pred[t], R[t]['db_id']) for t in range(N)})
with ProcessPoolExecutor(max_workers=20) as ex: EXE = dict(ex.map(sj, jobs, chunksize=64))
c = Counter()
for t in range(N):
    ps = EXE[(pred[t], R[t]['db_id'])]
    em_p = em(pred[t], t)
    if em_p: c['提交 EM 对'] += 1; continue
    mates = [k for k in POOL if ps is not None and EXE[(sql(k, t), R[t]['db_id'])] == ps]
    ok = [k for k in mates if em(sql(k, t), t)]
    if ok: c['提交 EM 错,同簇有 EM 对的候选'] += 1
    else: c['提交 EM 错,同簇也没有'] += 1
print(dict(c))
h = c['提交 EM 错,同簇有 EM 对的候选']
print(f'\n**簇内代表选择的 EM 上限:+{h} 轮 = +{100*h/N:.2f}pp QM-EM**(执行结果不变,TS/EX 不受影响)')
