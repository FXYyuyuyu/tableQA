#!/usr/bin/env python3
"""Full official metrics (QM/IM x EM/EX/TS) for the CURRENT BEST fair single-8B framework.
FULL-8 fair pool = retrieval cluster (e055/e054/e056/e057) + no-think (e005/e007) + e020 + NL-only,
each R1/R2-repaired, aggregated by exec-consensus (largest result-group). Verifies QM-TS==70.49 to
confirm the reconstruction, then prints all six official metrics. OFFLINE (no GPU)."""
import json, os, re, sys
from collections import defaultdict
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.join(os.getcwd(), 'src'))
sys.path.insert(0, os.path.join(os.getcwd(), 'src/experiments/e022_constraint_audit'))
from t2sql import executor
from t2sql.genutil import ex_correct
_saved = sys.argv; sys.argv = ['repair.py']
from repair import repair_join, repair_value, full_support, train_join_support  # noqa
from audit import load_schema  # noqa
sys.argv = _saved
from mtsql.common import bootstrap_paths
bootstrap_paths()
from mtsql.data.loader import load_dialogues

POOL = ['e055_retr_k6', 'e054_retrieval', 'e056_retr_k8', 'e057_retr_embed',
        'e005_full_qwen', 'e007_mult_qwen', 'e020_think_iso_retrieval']  # +NL-only = 8
_SCH = load_schema('sparc'); _TSUP = train_join_support('sparc', _SCH); _FSUP = {}


def repair(sql, db):
    if db not in _FSUP:
        _FSUP[db] = full_support(db, _SCH[db], _TSUP)
    dbp = os.path.join('data', 'sparc', 'database', db, db + '.sqlite')
    s1, _, _ = repair_join(sql, _SCH[db], _FSUP[db])
    if s1: sql = s1
    s2, _, _ = repair_value(sql, dbp)
    if s2: sql = s2
    return sql


def load(run):
    d = {}
    for l in open(f'src/runs/{run}/traces.jsonl', encoding='utf-8'):
        if l.strip():
            t = json.loads(l); d[(str(t['dialog_id']), t['turn_id'])] = t
    return d


def sig(sql, db):
    ex = executor.run(sql or '', db)
    return (tuple(sorted(ex.rows)), len(ex.columns)) if ex.status == 'ok' else None, ex


def consensus(cands, db):
    groups = defaultdict(list)
    for i, s in enumerate(cands):
        sg, ex = sig(s, db)
        if ex.status == 'ok' and ex.n_rows > 0:
            groups[sg].append(i)
    if groups:
        bs = max(groups, key=lambda g: (len(groups[g]), -min(groups[g])))
        return cands[min(groups[bs])]
    return cands[0]


def main():
    runs = {c: load(c) for c in POOL}
    e017 = load('e017_think_qwen')
    nl = {}
    for l in open('src/runs/e043_nlonly_clean/traces.jsonl', encoding='utf-8'):
        if l.strip():
            t = json.loads(l); nl[(str(t['dialog_id']), t['turn_id'])] = t['pred_sql']
    keys = sorted(e017, key=lambda k: (int(k[0]), k[1]))
    pick = {}; qm_ts = 0; n = 0
    for k in keys:
        db = e017[k]['db_id']; gold = e017[k]['gold']; n += 1
        cands = [repair(runs[c][k]['pred_sql'], db) for c in POOL if k in runs[c]]
        if k in nl: cands.append(repair(nl[k], db))
        p = consensus(cands, db); pick[k] = p
        qm_ts += bool(ex_correct(p, gold, db))
    print(f'reconstruction check: QM-TS(exec) = {100*qm_ts/n:.2f}  (target 70.49)  turns={n}', flush=True)

    # official evaluator: all six metrics
    out = 'src/experiments/e043_cascade'
    by_dlg = defaultdict(dict)
    for (d, ti), s in pick.items():
        by_dlg[int(d)][ti] = s if s.strip() else 'SELECT *'
    pred_path = f'{out}/pred_best8.sql'
    with open(pred_path, 'w', encoding='utf-8') as f:
        for i in range(max(by_dlg) + 1):
            if i > 0: f.write('\n')
            for j in sorted(by_dlg.get(i, {})):
                f.write(by_dlg[i][j] + '\n')
    from mtsql.common import dataset_dir
    from mtsql.evaluation.official import _parse_im
    from util.example import Example
    Example.configuration('sparc')
    dev = load_dialogues('sparc', 'dev')
    print('\n=== OFFICIAL metrics: BEST-8 fair single-8B (pred-H, gold-free) ===')
    for tag, dbd in (('ts', 'database-testsuite'), ('ex', 'database')):
        Example.evaluator.change_database(os.path.join(dataset_dir('sparc'), dbd))
        rpt = f'{out}/dev_{tag}_best8.txt'
        qm_em, qm = Example.evaluator.accuracy(pred_path, dev, rpt, etype='all')
        im_em, im = _parse_im(rpt)
        print(f'  {tag.upper()}: QM-EM {100*qm_em:.2f}  QM-{tag.upper()} {100*qm:.2f}  |  '
              f'IM-EM {100*im_em:.2f}  IM-{tag.upper()} {100*im:.2f}')
    print('BEST8_DONE', flush=True)


if __name__ == '__main__':
    main()
