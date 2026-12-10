#!/usr/bin/env python3
"""e220 与数据集无关的精简部署栈(SParC / CoSQL 同一实现,用于跨数据集验证):
  1 候选 = 各槽运行的 pred_sql;R1(外键连接修复)+ R2(取值修复),修复后须执行成功才采用;
  2 原库执行,按结果签名投票(列序无关;空结果签名带列名 = 收空版);最多票,平票取槽位靠前;
  3 簇内代表 = 写法先验(anatomy.E.form);4 H1b(问句未要计数时删只用于排序的聚合);
  5 官方评测器(TS = test-suite 库,EX = 原库)六指标;另报两配置逐轮 EX 胜负与对话级 IM 胜负。
用法:python stack_portable.py <dataset> <tag> <run1,run2,...> [<对照 tag>]"""
import json, os, sys, sqlite3
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e158_calibration_hints', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e022_constraint_audit']
from mtsql.common import bootstrap_paths, dataset_dir, db_path
bootstrap_paths()
from mtsql.data.loader import load_dialogues
from mtsql.evaluation.official import _parse_im
from mtsql.execution import executor
from util.example import Example
from h1_rule import rewrite as h1b
_sv = sys.argv; sys.argv = ['repair.py']
from repair import repair_join, repair_value, full_support, train_join_support
from audit import load_schema
sys.argv = _sv
import anatomy as A

OUT = 'src/experiments/e220_cosql/out'; os.makedirs(OUT, exist_ok=True)
DS = sys.argv[1]; TAG = sys.argv[2]; RUNS = sys.argv[3].split(','); CMP = sys.argv[4] if len(sys.argv) > 4 else None
SCH = load_schema(DS); TSUP = train_join_support(DS, SCH); FS = {}


def repair(a):
    sql, db = a
    if not sql: return a, sql
    try:
        if db not in FS: FS[db] = full_support(db, SCH[db], TSUP)
        s1, _, _ = repair_join(sql, SCH[db], FS[db]); s = s1 or sql
        s2, _, _ = repair_value(s, os.path.join(dataset_dir(DS), 'database', db, db + '.sqlite')); s = s2 or s
    except Exception:
        s = sql
    if s != sql:
        r = executor.run(s, db_path(DS, db))
        if r.status != 'ok': s = sql
    return a, s


def sig(a):
    sql, db = a
    r = executor.run(sql or '', db_path(DS, db))
    if r.status != 'ok': return a, None
    if not r.rows: return a, ('EMPTY', tuple(c.lower() for c in (r.columns or [])))
    cols = sorted(zip(*r.rows), key=lambda c: sorted(map(repr, c)))
    return a, tuple(sorted(map(repr, zip(*cols))))


def main():
    D = load_dialogues(DS, 'dev')
    T = {}
    for run in RUNS:
        for l in open(f'src/runs/{run}/traces.jsonl', encoding='utf-8'):
            t = json.loads(l); T[(run, int(t['dialog_id']), int(t['turn_id']))] = t['pred_sql'] or ''
    turns = [(i, j, d['database_id'], t['utterance']) for i, d in enumerate(D) for j, t in enumerate(d['interaction'])]
    jobs = sorted({(T.get((r, i, j), ''), db) for r in RUNS for i, j, db, q in turns})
    with ProcessPoolExecutor(max_workers=24) as ex: REP = dict(ex.map(repair, jobs, chunksize=32))
    jobs2 = sorted({(REP[a], a[1]) for a in jobs} | set(jobs))
    with ProcessPoolExecutor(max_workers=24) as ex: SG = dict(ex.map(sig, [(s, db) for s, db in jobs2], chunksize=64))
    pred = {}
    for i, j, db, q in turns:
        cands = [(REP[(T.get((r, i, j), ''), db)], s) for s, r in enumerate(RUNS)]
        g = defaultdict(list)
        for sql, slot in cands:
            k = SG.get((sql, db))
            if k is not None: g[k].append((sql, slot))
        if not g: sel = cands[0][0]
        else:
            w = max(g, key=lambda k: (len(g[k]), -min(sl for _, sl in g[k])))
            sel = max(g[w], key=lambda x: (float(A.E.SIGN @ A.E.form(x[0])), -x[1]))[0]
        pred[(i, j)] = h1b(sel, q, True) or sel
    p = f'{OUT}/pred_{DS}_{TAG}.sql'
    with open(p, 'w', encoding='utf-8') as f:
        for i, d in enumerate(D):
            if i > 0: f.write('\n')
            for j in range(len(d['interaction'])): f.write((pred[(i, j)] or 'SELECT *') + '\n')
    Example.configuration(DS)
    m = {}
    for t, dbd in (('ts', 'database-testsuite'), ('ex', 'database')):
        Example.evaluator.change_database(os.path.join(dataset_dir('sparc' if dbd == 'database-testsuite' else DS), dbd))   # e220:CoSQL 自带 test-suite 只有原库(TS≡EX),同 20 库改用 SParC 扩充库
        qm_em, qm = Example.evaluator.accuracy(p, D, f'{OUT}/eval_{t}_{DS}_{TAG}.txt', etype='all')
        im_em, im = _parse_im(f'{OUT}/eval_{t}_{DS}_{TAG}.txt')
        m[f'QM-{t.upper()}'] = 100 * qm; m[f'IM-{t.upper()}'] = 100 * im; m['QM-EM'] = 100 * qm_em; m['IM-EM'] = 100 * im_em
    print(f'{DS} {TAG}({len(RUNS)} 槽):QM-EM {m["QM-EM"]:.2f} QM-TS {m["QM-TS"]:.2f} QM-EX {m["QM-EX"]:.2f} | IM-EM {m["IM-EM"]:.2f} IM-TS {m["IM-TS"]:.2f} IM-EX {m["IM-EX"]:.2f}')
    json.dump({'metrics': m, 'runs': RUNS}, open(f'{OUT}/metrics_{DS}_{TAG}.json', 'w'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
