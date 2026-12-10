#!/usr/bin/env python3
"""e220:CoSQL dev 候选缓存(与 e081 SParC 缓存同格式):每轮 dialog_id / turn_id / db_id / gold / question / cands(8 槽 = e170 池组成,
槽名沿用 SParC 缓存),cand.sql 经 R1 / R2 修复,cand.ts = test-suite 判对(CoSQL dev 与 SParC dev 同 20 个库)。"""
import json, os, sys
from concurrent.futures import ProcessPoolExecutor
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'; os.chdir(REPO); sys.path[:0] = [REPO, 'src', 'src/experiments/e022_constraint_audit']
from mtsql.common import bootstrap_paths; bootstrap_paths()
from mtsql.data.loader import load_dialogues
from t2sql.genutil import ex_correct
_sv = sys.argv; sys.argv = ['repair.py']
from repair import repair_join, repair_value, full_support, train_join_support
from audit import load_schema
sys.argv = _sv
SCH = load_schema('sparc'); TSUP = train_join_support('sparc', SCH); FS = {}
SLOTS = [('e055_retr_k6', 'e220c_e055fp'), ('e054_retrieval', 'e220c_plan2'), ('e056_retr_k8', 'e220c_edit'), ('e057_retr_embed', 'e220c_e170'),
         ('e005_full_qwen', 'e220c_e005'), ('e007_mult_qwen', 'e220c_e007'), ('e020_think_iso_retrieval', 'e220c_chainrw'), ('NL_only', 'e220c_compedit')]


def rep(sql, db):
    if db not in FS: FS[db] = full_support(db, SCH[db], TSUP)
    try:
        s1, _, _ = repair_join(sql, SCH[db], FS[db]); sql = s1 or sql
        s2, _, _ = repair_value(sql, os.path.join('data', 'sparc', 'database', db, db + '.sqlite')); return s2 or sql
    except Exception:
        return sql


def job(a):
    sql, gold, db = a
    s = rep(sql, db) if sql else ''
    return a, (s, bool(ex_correct(s, gold, db)) if s else False)


D = load_dialogues('cosql', 'dev'); T = {}
for nm, run in SLOTS:
    for l in open(f'src/runs/{run}/traces.jsonl', encoding='utf-8'):
        t = json.loads(l); T[(run, int(t['dialog_id']), int(t['turn_id']))] = t['pred_sql'] or ''
rows = [(i, j, d['database_id'], t['query'], t['utterance']) for i, d in enumerate(D) for j, t in enumerate(d['interaction'])]
jobs = sorted({(T[(run, i, j)], g, db) for nm, run in SLOTS for i, j, db, g, q in rows})
with ProcessPoolExecutor(max_workers=20) as ex: RES = dict(ex.map(job, jobs, chunksize=8))
with open('src/experiments/e220_cosql/cache_cosql.jsonl', 'w', encoding='utf-8') as f:
    for i, j, db, g, q in rows:
        cands = [dict(name=nm, sql=RES[(T[(run, i, j)], g, db)][0], ts=RES[(T[(run, i, j)], g, db)][1]) for nm, run in SLOTS]
        f.write(json.dumps(dict(dialog_id=str(i), turn_id=j, db_id=db, gold=g, question=q, cands=cands), ensure_ascii=False) + '\n')
print(len(rows), '轮')
