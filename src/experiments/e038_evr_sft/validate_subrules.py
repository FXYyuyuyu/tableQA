#!/usr/bin/env python3
"""e038 Stage B-diagnostic (zero cost): validate HIGH-PRECISION structural sub-rules on the TRAIN
pool, split by DATABASE (induce on half the train DBs, validate on the held-out half). Only rules
meeting ALL gates survive into the online verifier. NEVER tuned on SParC dev.

Gates (user 2026-07-23): fires>=30, precision>=0.95, Wilson-95%-lower>=0.85, false-trigger on
CORRECT SQL <=5%.

Rules tested (structural, question<->SQL only, no gold, no generic whole-entity/attribute):
  R_count   'how many/number of' but no COUNT
  R_avg     'average/mean' but no AVG
  R_max     'maximum/highest/largest/most/longest/oldest' but no MAX and no ORDER-BY-DESC-LIMIT1
  R_min     'minimum/lowest/smallest/least/fewest/shortest/youngest' but no MIN and no OB-ASC-LIMIT1
  R_sum     'total/sum' but no SUM
  R_distinct 'distinct/different/unique' but no DISTINCT
Also re-audits the execution-evidence components (exec/fk/domain) and a tightened domain variant.

Usage: PYTHONPATH=src:. python src/experiments/e038_evr_sft/validate_subrules.py
"""
import json
import math
import os
import re
import sys
from collections import defaultdict

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), 'src'))
sys.path.insert(0, os.path.join(os.getcwd(), 'src/experiments/e024_error_mining'))

import sqlglot
from sqlglot import exp
from mine import main_db_correct
from mtsql.gen.parser import structured_postprocess
from t2sql import executor

POOL = ['e024_train_mining', 'e031_e014_train', 'e038a_train_e008a',
        'e038b_train_e020', 'e038c_train_e005']


def load(run):
    d = {}
    p = f'src/runs/{run}/traces.jsonl'
    if os.path.exists(p):
        for l in open(p, encoding='utf-8'):
            t = json.loads(l)
            d[(t['dialog_id'], t['turn_id'])] = t
    return d


def raw_sql(t):
    try:
        return structured_postprocess(t.get('response') or '', '')
    except Exception:
        return ''


def parse(sql):
    try:
        return sqlglot.parse_one(sql.replace('"', "'"), read='sqlite')
    except Exception:
        return None


def has_agg(ast, cls):
    return ast is not None and any(isinstance(n, cls) for n in ast.find_all(exp.AggFunc))


def has_order_limit(ast, desc):
    if ast is None:
        return False
    sel = ast.find(exp.Select)
    if sel is None or not sel.args.get('order') or not sel.args.get('limit'):
        return False
    for o in sel.args['order'].expressions:
        if bool(o.args.get('desc')) == desc:
            return True
    return False


def has_distinct(ast):
    if ast is None:
        return False
    sel = ast.find(exp.Select)
    return bool(sel and sel.args.get('distinct'))


Q = {
    'R_count': re.compile(r'\b(how many|number of|count of)\b'),
    'R_avg': re.compile(r'\b(average|avg|mean)\b'),
    'R_max': re.compile(r'\b(maximum|highest|largest|most|greatest|longest|oldest|top)\b'),
    'R_min': re.compile(r'\b(minimum|lowest|smallest|least|fewest|shortest|youngest)\b'),
    'R_sum': re.compile(r'\b(total|sum)\b'),
    'R_distinct': re.compile(r'\b(distinct|different|unique)\b'),
}


def fires(rule, question, ast):
    q = question.lower()
    if not Q[rule].search(q):
        return False
    if rule == 'R_count':
        return not has_agg(ast, exp.Count)
    if rule == 'R_avg':
        return not has_agg(ast, exp.Avg)
    if rule == 'R_max':
        return not has_agg(ast, exp.Max) and not has_order_limit(ast, desc=True)
    if rule == 'R_min':
        return not has_agg(ast, exp.Min) and not has_order_limit(ast, desc=False)
    if rule == 'R_sum':
        return not has_agg(ast, exp.Sum)
    if rule == 'R_distinct':
        return not has_distinct(ast)
    return False


def wilson_lower(k, n, z=1.96):
    if n == 0:
        return 0.0
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - m) / d


def main():
    data = {r: load(r) for r in POOL}
    avail = [r for r in POOL if data[r]]
    # database split for held-out validation (hash db id -> A/B)
    def db_half(db):
        return 'A' if int(__import__('hashlib').sha1(db.encode()).hexdigest(), 16) % 2 == 0 else 'B'

    # collect all (proposal) instances
    inst = []
    seen = set()
    for r in avail:
        for k, t in data[r].items():
            rs = raw_sql(t)
            if not rs:
                continue
            gold_wrong = not bool(main_db_correct(rs, t['gold'], t['db_id']))
            inst.append((t['db_id'], t['question'], rs, gold_wrong, parse(rs)))
    print(f'instances: {len(inst)} proposals from {len(avail)} branches\n')

    print(f'{"rule":12s} {"half":4s} {"fires":>6s} {"prec":>6s} {"wilson_lo":>9s} '
          f'{"FP_on_correct":>13s}  gate')
    survivors = {}
    for rule in Q:
        for half in ('A', 'B', 'ALL'):
            sub = [x for x in inst if half == 'ALL' or db_half(x[0]) == half]
            fired = [x for x in sub if fires(rule, x[1], x[4])]
            nf = len(fired)
            tp = sum(x[3] for x in fired)            # fired AND gold-wrong
            fp = nf - tp                              # fired AND gold-correct (false修)
            prec = tp / nf if nf else 0
            wl = wilson_lower(tp, nf)
            n_correct = sum(not x[3] for x in sub)
            fp_rate = fp / n_correct if n_correct else 0
            gate = (nf >= 30 and prec >= 0.95 and wl >= 0.85 and fp_rate <= 0.05)
            mark = ' **PASS**' if (gate and half == 'ALL') else ''
            print(f'{rule:12s} {half:4s} {nf:6d} {100*prec:5.0f}% {100*wl:8.0f}% '
                  f'{100*fp_rate:12.1f}%  {"PASS" if gate else "fail"}{mark}')
            if half == 'ALL' and gate:
                survivors[rule] = {'fires': nf, 'precision': prec, 'wilson_lo': wl}
        print()

    # execution-evidence components re-audit (exec/fk/domain) + tightened domain
    print('=== execution-evidence components (for reference) ===')
    from mtsql.repair import Repairer
    rep = Repairer('sparc')
    comp = defaultdict(lambda: [0, 0])  # [fires, goldwrong]
    for db, q, sql, gw, ast in inst:
        ex = executor.run(sql, db)
        if ex.status != 'ok':
            comp['exec'][0] += 1; comp['exec'][1] += gw
        _, info = rep.repair(sql, db)
        if info['r1']:
            comp['fk'][0] += 1; comp['fk'][1] += gw
        if info['r2']:
            comp['domain'][0] += 1; comp['domain'][1] += gw
    for c, (nf, tp) in comp.items():
        prec = tp / nf if nf else 0
        print(f'  {c:8s} fires {nf:5d}  precision {100*prec:.0f}%  wilson_lo {100*wilson_lower(tp,nf):.0f}%')

    print(f'\nSURVIVING intent sub-rules (>=0.95 prec, >=0.85 wilson, >=30 fires, <=5% FP): '
          f'{list(survivors)}')
    json.dump({'survivors': survivors}, open('src/experiments/e038_evr_sft/data/subrules.json', 'w'),
              indent=2)


if __name__ == '__main__':
    main()
