#!/usr/bin/env python3
"""Compose M2 (prior-distrust -> re-derive) with the P4 exec-grounding stack. Zero-cost, offline.
P4 = repair(R1+R2) each of 6 configs -> exec-consensus pick. M2-on-P4: where the shape gate fires
(prior suspect), use NL-only re-derive instead of P4. Also test NL-only as a 7th consensus candidate.

Usage: PYTHONPATH=src:. python src/experiments/e043_cascade/compose_m2_p4.py
"""
import json
import os
import re
import sys
from collections import defaultdict

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), 'src'))
sys.path.insert(0, os.path.join(os.getcwd(), 'src/experiments/e022_constraint_audit'))
from t2sql import executor
from t2sql.genutil import ex_correct
_saved = sys.argv
sys.argv = ['repair.py']
from repair import repair_join, repair_value, full_support, train_join_support  # noqa
from audit import load_schema  # noqa
sys.argv = _saved
from mtsql.common import bootstrap_paths
bootstrap_paths()
from mtsql.data.loader import load_dialogues

CONFIGS = ['e017_think_qwen', 'e014_iso_reason_qwen', 'e023_ds7b_dev', 'e005_full_qwen',
           'e020_think_iso_retrieval', 'e007_mult_qwen']
SCALAR = re.compile(r'\b(how many|number of|count of|total number|the count|the average|the maximum|'
                    r'the minimum|the total|the sum|average of|maximum of|minimum of)\b', re.I)
_SCH = load_schema('sparc'); _TSUP = train_join_support('sparc', _SCH); _FSUP = {}


def repair(sql, db):
    if db not in _FSUP:
        _FSUP[db] = full_support(db, _SCH[db], _TSUP)
    dbp = os.path.join('data', 'sparc', 'database', db, db + '.sqlite')
    s1, _, _ = repair_join(sql, _SCH[db], _FSUP[db])
    if s1:
        sql = s1
    s2, _, _ = repair_value(sql, dbp)
    if s2:
        sql = s2
    return sql


def sig(sql, db):
    ex = executor.run(sql or '', db)
    return (tuple(sorted(ex.rows)), len(ex.columns)) if ex.status == 'ok' else None, ex


def align_nlonly():
    """clean vLLM NL-only traces, keyed by (dialog_id, turn_id)."""
    out = {}
    for l in open('src/runs/e043_nlonly_clean/traces.jsonl', encoding='utf-8'):
        if l.strip():
            t = json.loads(l); out[(str(t['dialog_id']), t['turn_id'])] = t['pred_sql']
    return out


def load(run):
    d = {}
    for l in open(f'src/runs/{run}/traces.jsonl', encoding='utf-8'):
        if l.strip():
            t = json.loads(l); d[(str(t['dialog_id']), t['turn_id'])] = t
    return d


def consensus(cands, db, extra=None):
    """cands: list of repaired sqls; extra: optional extra candidate (NL-only). exec-consensus pick."""
    pool = list(cands) + ([extra] if extra else [])
    groups = defaultdict(list)
    for i, s in enumerate(pool):
        sg, ex = sig(s, db)
        if ex.status == 'ok' and ex.n_rows > 0:
            groups[sg].append(i)
    if groups:
        bs = max(groups, key=lambda g: (len(groups[g]), -min(groups[g])))
        return pool[min(groups[bs])]
    return pool[0]


def shape_gate(prior_q, prior_sql, db):
    ex = executor.run(prior_sql or '', db)
    if ex.status != 'ok':
        return True
    if SCALAR.search(prior_q or ''):
        return not (ex.n_rows == 1 and len(ex.columns) == 1)
    return ex.n_rows == 0


def main():
    runs = {c: load(c) for c in CONFIGS}
    nl = align_nlonly()
    e017 = runs['e017_think_qwen']
    by = defaultdict(dict)
    for (d, ti), t in e017.items():
        by[d][ti] = t
    keys = sorted(runs[CONFIGS[0]], key=lambda k: (int(k[0]), k[1]))

    c = defaultdict(int)
    n = 0
    p4nl7 = {}
    for k in keys:
        d, ti = k
        db = e017[k]['db_id']; gold = e017[k]['gold']
        n += 1
        rcands = [repair(runs[cf][k]['pred_sql'], db) for cf in CONFIGS if k in runs[cf]]
        p4 = consensus(rcands, db)
        nlp = nl.get(k)
        gate = False
        if ti > 0 and (ti - 1) in by[d]:
            prev = by[d][ti - 1]
            gate = shape_gate(prev['question'], prev['pred_sql'], db)
        ok = lambda s: bool(ex_correct(s, gold, db))
        c['P4'] += ok(p4)
        c['M2onP4'] += ok(nlp) if (gate and nlp is not None) else ok(p4)
        pick = consensus(rcands, db, extra=repair(nlp, db) if nlp else None)
        c['P4+nl7'] += ok(pick)
        p4nl7[k] = pick
        c['e017'] += ok(e017[k]['pred_sql'])

    print(f'turns={n}')
    for kk, lbl in [('e017', 'e017 pred-H (base)'), ('P4', 'P4 exec-stack'),
                    ('M2onP4', 'M2-on-P4 (gate->NL-only)'), ('P4+nl7', 'P4 + NL-only 7th candidate')]:
        print(f'  {lbl:30s}: {100*c[kk]/n:.2f}   (Δ vs P4 {100*(c[kk]-c["P4"])/n:+.2f})')

    # official evaluator on P4+NL7 (full QM/IM x EM/EX/TS)
    out = 'src/experiments/e043_cascade'
    by_dlg = defaultdict(dict)
    for (d, ti), s in p4nl7.items():
        by_dlg[int(d)][ti] = s if s.strip() else 'SELECT *'
    pred_path = f'{out}/pred_p4nl7.sql'
    with open(pred_path, 'w', encoding='utf-8') as f:
        for i in range(max(by_dlg) + 1):
            if i > 0:
                f.write('\n')
            for j in sorted(by_dlg.get(i, {})):
                f.write(by_dlg[i][j] + '\n')
    from mtsql.common import dataset_dir
    from mtsql.evaluation.official import _parse_im
    from util.example import Example
    Example.configuration('sparc')
    dev = load_dialogues('sparc', 'dev')
    print('\n=== OFFICIAL evaluator: P4 + NL-only 7th candidate (clean vLLM) ===')
    for tag, dbd in (('ts', 'database-testsuite'), ('ex', 'database')):
        Example.evaluator.change_database(os.path.join(dataset_dir('sparc'), dbd))
        rpt = f'{out}/dev_{tag}_p4nl7.txt'
        qm_em, qm = Example.evaluator.accuracy(pred_path, dev, rpt, etype='all')
        im_em, im = _parse_im(rpt)
        print(f'  {tag.upper()}: QM-EM {100*qm_em:.2f} QM-{tag.upper()} {100*qm:.2f} '
              f'IM-EM {100*im_em:.2f} IM-{tag.upper()} {100*im:.2f}')


if __name__ == '__main__':
    main()
