#!/usr/bin/env python3
"""H2 gate evaluation: projection-convention system prompt (A/B on the SAME first-N dev dialogs).

Baseline  = base CoE run   (log/sparc/<RUN>/detailed.json, dialogs 0..N-1)
Treatment = --proj_conv run (log/sparc/<RUN>__projconv/detailed.json)

Reports per side: QM-EX (single db), QM-TS (testsuite multi-db), IM-TS, v2 category counts of
EX-fail turns (esp. projection_only), plus the turn-level flip matrix (fixed / broken, by category).

GATE (from RESEARCH_LEDGER H2): projection_only failures drop >= 1/3 AND QM net-positive; else kill.

Usage: python scripts/h2_eval.py [--n 60]
"""
import argparse, json, os, sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eval.exec_eval import eval_exec_match

import importlib.util
_spec = importlib.util.spec_from_file_location(
    'aet', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'analyze_error_types.py'))
aet = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(aet)

RUN = 'deepseek-v4-pro__seed_42__eot_pf__content_3__db_4__shot_per_db_4__coe'
BASE = os.path.join('log', 'sparc', RUN)
TREAT = BASE + '__projconv'
DB_EX = os.path.join('data', 'sparc', 'database')
DB_TS = os.path.join('data', 'sparc', 'database-testsuite')

_cache = {}
def ex_match(pred, gold, db, root):
    key = (pred, gold, db, root)
    if key not in _cache:
        p = os.path.join(root, db, db + '.sqlite')
        try:
            _cache[key] = eval_exec_match(db=p, p_str=pred, g_str=gold, plug_value=False,
                                          keep_distinct=False, progress_bar_for_each_datapoint=False) == 1
        except Exception:
            _cache[key] = False
    return _cache[key]


def load(side_dir, n):
    d = json.load(open(os.path.join(side_dir, 'detailed.json'), encoding='utf-8'))
    out = []
    for i in range(n):
        dlg = d.get(str(i))
        if dlg is None:
            break
        out.append(dlg)
    return out


def score(dialogs, schema):
    turns = {}
    for i, dlg in enumerate(dialogs):
        for j, t in enumerate(dlg['turns']):
            ex = ex_match(t['pred'], t['gold'], dlg['db_id'], DB_EX)
            ts = ex_match(t['pred'], t['gold'], dlg['db_id'], DB_TS)
            cat = None
            if not ex:
                cat = aet.classify({'db_id': dlg['db_id'], 'pred': t['pred'], 'gold': t['gold']},
                                   schema)['cat']
            turns[(i, j)] = {'ex': ex, 'ts': ts, 'cat': cat, 'q': t['utterance'],
                             'pred': t['pred'], 'gold': t['gold']}
    return turns


def summarize(name, turns, n_dialogs):
    n = len(turns)
    qm_ex = sum(t['ex'] for t in turns.values()) / n
    qm_ts = sum(t['ts'] for t in turns.values()) / n
    im_ts = sum(all(turns[k]['ts'] for k in turns if k[0] == i)
                for i in range(n_dialogs)) / n_dialogs
    cats = Counter(t['cat'] for t in turns.values() if t['cat'])
    print(f'\n[{name}] turns={n}  QM-EX {qm_ex:.4f}  QM-TS {qm_ts:.4f}  IM-TS {im_ts:.4f}')
    print(f'  EX-fail categories: {dict(cats)}')
    return qm_ex, qm_ts, cats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=60)
    a = ap.parse_args()
    schema = aet.build_schema(os.path.join('data', 'sparc', 'tables.json'))
    base = load(BASE, a.n)
    treat = load(TREAT, a.n)
    n = min(len(base), len(treat))
    if n < a.n:
        print(f'note: only {n} dialogs available on both sides (treatment may still be running)')
    bt = score(base[:n], schema)
    tt = score(treat[:n], schema)
    b_ex, b_ts, b_cats = summarize('BASELINE ', bt, n)
    t_ex, t_ts, t_cats = summarize('PROJ_CONV', tt, n)

    # flip matrix on single-db EX
    fixed, broken = [], []
    for k in bt:
        if k in tt:
            if not bt[k]['ex'] and tt[k]['ex']:
                fixed.append((k, bt[k]['cat']))
            if bt[k]['ex'] and not tt[k]['ex']:
                broken.append((k, tt[k]['cat']))
    print(f'\n=== flips (single-db EX) ===')
    print(f'  fixed  {len(fixed)}: by baseline category {Counter(c for _, c in fixed)}')
    print(f'  broken {len(broken)}: by treatment category {Counter(c for _, c in broken)}')
    for k, c in broken[:8]:
        print(f'    BROKE [{c}] {bt[k]["q"][:60]}\n      base: {bt[k]["pred"][:90]}\n      new : {tt[k]["pred"][:90]}')

    bp, tp = b_cats.get('projection_only', 0), t_cats.get('projection_only', 0)
    drop = 1 - tp / max(bp, 1)
    net = t_ts - b_ts
    verdict = 'PASS' if (drop >= 1/3 and net > 0) else 'FAIL'
    print(f'\n=== H2 GATE ===')
    print(f'  projection_only: {bp} -> {tp}  (drop {100*drop:.0f}%, need >=33%)')
    print(f'  QM-TS delta: {net:+.4f} (need >0)   QM-EX delta: {t_ex - b_ex:+.4f}')
    print(f'  -> {verdict}')


if __name__ == '__main__':
    main()
