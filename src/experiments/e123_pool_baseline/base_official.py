#!/usr/bin/env python3
"""基线单链的官方六指标(R1/R2 确定性修复后,与部署同口径)。"""
import json, os, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
sys.path.insert(0, 'src/experiments/e022_constraint_audit'); sys.path.insert(0, 'src/experiments/e081_contrastive')
from mtsql.common import bootstrap_paths, dataset_dir; bootstrap_paths()
from mtsql.data.loader import load_dialogues
from mtsql.evaluation.official import _parse_im
from util.example import Example
Example.configuration('sparc')
_sv = sys.argv; sys.argv = ['repair.py']
from repair import repair_join, repair_value, full_support, train_join_support
from audit import load_schema
sys.argv = _sv
SCH = load_schema('sparc'); TSUP = train_join_support('sparc', SCH); FS = {}
def rep(sql, db):
    if db not in FS: FS[db] = full_support(db, SCH[db], TSUP)
    s1, _, _ = repair_join(sql, SCH[db], FS[db])
    if s1: sql = s1
    s2, _, _ = repair_value(sql, os.path.join('data', 'sparc', 'database', db, db + '.sqlite'))
    return s2 or sql
OUT = '/tmp/claude-1008/-data-fxy-workspace-text2sql-multiturn-GPT/a298f15e-510b-4d56-90af-0f2b87b1e008/scratchpad/e123'
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
dev = load_dialogues('sparc', 'dev')
def w(a):
    s, db = a
    try: return a, rep(s, db) if s else ''
    except Exception: return a, s
cols = ['QM-EM', 'QM-TS', 'QM-EX', 'IM-EM', 'IM-TS', 'IM-EX']
print(f'  {"配置":<28}' + ' '.join(f'{c:>7s}' for c in cols))
for run in sys.argv[1:]:
    tag = os.path.basename(run.rstrip('/'))
    tr = {}
    for l in open(f'{run}/traces.jsonl', encoding='utf-8'):
        t = json.loads(l); tr[(str(t['dialog_id']), int(t['turn_id']))] = t['pred_sql'] or ''
    raw = [tr.get((str(r['dialog_id']), r['turn_id']), '') for r in R]
    jobs = sorted({(s, r['db_id']) for s, r in zip(raw, R)})
    with ProcessPoolExecutor(max_workers=16) as ex: FIX = dict(ex.map(w, jobs, chunksize=32))
    sqls = [FIX[(s, r['db_id'])] for s, r in zip(raw, R)]
    by = defaultdict(dict)
    for r, s in zip(R, sqls): by[int(r['dialog_id'])][r['turn_id']] = s or 'SELECT *'
    p = f'{OUT}/pred_{tag}.sql'
    with open(p, 'w', encoding='utf-8') as f:
        for i in range(max(by)+1):
            if i > 0: f.write('\n')
            for j in sorted(by.get(i, {})): f.write(by[i][j] + '\n')
    m = {}
    for t, dbd in (('ts', 'database-testsuite'), ('ex', 'database')):
        Example.evaluator.change_database(os.path.join(dataset_dir('sparc'), dbd))
        qm_em, qm = Example.evaluator.accuracy(p, dev, f'{OUT}/dev_{t}_{tag}.txt', etype='all')
        im_em, im = _parse_im(f'{OUT}/dev_{t}_{tag}.txt')
        m[f'QM-{t.upper()}'] = 100*qm; m[f'IM-{t.upper()}'] = 100*im; m['QM-EM'] = 100*qm_em; m['IM-EM'] = 100*im_em
    print(f'  {tag:<30}' + ' '.join(f'{m[c]:7.2f}' for c in cols), flush=True)
