#!/usr/bin/env python3
"""默认内核 vs 批不变内核:同一份 40 对话基准上的指标差异(同口径 R1/R2 修复 + test-suite / 原库)。"""
import json, os, sys
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
sys.path.insert(0, 'src/experiments/e022_constraint_audit')
from mtsql.common import bootstrap_paths; bootstrap_paths()
from t2sql import executor
from t2sql.genutil import ex_correct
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
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
KEY = {(str(r['dialog_id']), r['turn_id']): t for t, r in enumerate(R)}
RUNS = [('默认内核·抽样1', 'e137_pre_a'), ('默认内核·抽样2', 'e137_pre_b'),
        ('批不变内核·抽样1', 'e137_bi_a'), ('批不变内核·抽样2', 'e137_bi_b')]
P = {}
for nm, run in RUNS:
    d = {}
    for l in open(f'src/runs/{run}/traces.jsonl', encoding='utf-8'):
        t = json.loads(l); k = KEY.get((str(t['dialog_id']), t['turn_id']))
        if k is not None: d[k] = (t['pred_sql'] or '').strip()
    P[nm] = d
common = sorted(set.intersection(*[set(v) for v in P.values()]))
print(f'共同轮次 {len(common)}(来自 40 个对话)')
def work(a):
    s, db, g = a
    try: s2 = rep(s, db) if s else ''
    except Exception: s2 = s
    ts = bool(ex_correct(s2, g, db)) if s2 else False
    e1, e2 = executor.run(s2 or '', db), executor.run(g, db)
    ex = (e1.status == 'ok' and e2.status == 'ok'
          and sorted(map(tuple, e1.rows), key=repr) == sorted(map(tuple, e2.rows), key=repr))
    return a, (ts, ex, s2)
jobs = sorted({(P[nm][t], R[t]['db_id'], R[t]['gold']) for nm, _ in RUNS for t in common})
with ProcessPoolExecutor(max_workers=16) as ex: OUT = dict(ex.map(work, jobs))
print(f'\n{"运行":<18}{"TS 正确":>9}{"EX 正确":>9}{"EM(修复后逐字)":>16}')
for nm, _ in RUNS:
    ts = sum(OUT[(P[nm][t], R[t]['db_id'], R[t]['gold'])][0] for t in common)
    exx = sum(OUT[(P[nm][t], R[t]['db_id'], R[t]['gold'])][1] for t in common)
    em = sum(' '.join(OUT[(P[nm][t], R[t]['db_id'], R[t]['gold'])][2].lower().split())
             == ' '.join(R[t]['gold'].lower().split()) for t in common)
    print(f'{nm:<20}{100*ts/len(common):>8.2f}%{100*exx/len(common):>8.2f}%{100*em/len(common):>15.2f}%')
a, b = P['默认内核·抽样1'], P['批不变内核·抽样1']
print(f'\n两种内核输出的 SQL 逐字相同:{100*sum(a[t]==b[t] for t in common)/len(common):.1f}%')
d1 = [t for t in common if OUT[(a[t], R[t]['db_id'], R[t]['gold'])][0] != OUT[(b[t], R[t]['db_id'], R[t]['gold'])][0]]
print(f'判定结果不同的轮:{len(d1)}(默认对/批不变错 {sum(1 for t in d1 if OUT[(a[t],R[t]["db_id"],R[t]["gold"])][0])},反向 {len(d1)-sum(1 for t in d1 if OUT[(a[t],R[t]["db_id"],R[t]["gold"])][0])})')
