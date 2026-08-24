#!/usr/bin/env python3
"""H2 full-dev A/B on TS (testsuite multi-db) — the metric that matches the paper table.

Both sides' per-turn TS labels are computed HERE from the same evaluator (base pred vs treatment
pred over all 422 SParC dev dialogs), so QM-TS/IM-TS and the flip matrix are self-consistent and
comparable. A persistent cache keyed by (db|gold|pred) makes it resumable and cheap to rerun.

GATE (RESEARCH_LEDGER H2): projection_only TS-fails drop >= 1/3 AND QM-TS net > 0.

Usage: python scripts/h2_eval_full.py            # runs both sides, prints verdict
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
DB_TS = os.path.join('data', 'sparc', 'database-testsuite')
CACHE_PATH = os.path.join('log', 'sparc', 'h2_ts_cache.json')

_cache = json.load(open(CACHE_PATH)) if os.path.exists(CACHE_PATH) else {}
_dirty = 0
def ts_ok(pred, gold, db):
    global _dirty
    key = f'{db}|{gold}|{pred}'
    if key in _cache:
        return _cache[key]
    p = os.path.join(DB_TS, db, db + '.sqlite')
    try:
        r = eval_exec_match(db=p, p_str=pred, g_str=gold, plug_value=False,
                            keep_distinct=False, progress_bar_for_each_datapoint=False) == 1
    except Exception:
        r = False
    _cache[key] = r; _dirty += 1
    if _dirty % 100 == 0:
        json.dump(_cache, open(CACHE_PATH, 'w'))
    return r


def score_side(name, schema, other_detailed=None):
    d = json.load(open(os.path.join(name, 'detailed.json'), encoding='utf-8'))
    turns = {}
    keys = sorted(d.keys(), key=int)
    for c, i in enumerate(keys):
        for j, t in enumerate(d[i]['turns']):
            ok = ts_ok(t['pred'], t['gold'], d[i]['db_id'])
            cat = None
            if not ok:
                cat = aet.classify({'db_id': d[i]['db_id'], 'pred': t['pred'], 'gold': t['gold']},
                                   schema)['cat']
            turns[(i, j)] = {'ts': ok, 'cat': cat, 'q': t['utterance'],
                             'pred': t['pred'], 'db': d[i]['db_id']}
        if (c + 1) % 50 == 0:
            print(f'  [{os.path.basename(name)}] {c+1}/{len(keys)} dialogs...', flush=True)
    return turns, keys


def summ(tag, turns, keys):
    n = len(turns)
    qm = sum(t['ts'] for t in turns.values()) / n
    im = sum(all(turns[k]['ts'] for k in turns if k[0] == i) for i in keys) / len(keys)
    cats = Counter(t['cat'] for t in turns.values() if t['cat'])
    print(f'[{tag}] dialogs={len(keys)} turns={n}  QM-TS {qm:.4f}  IM-TS {im:.4f}')
    print(f'    EX(TS)-fail cats: {dict(cats)}')
    return qm, im, cats


def main():
    schema = aet.build_schema(os.path.join('data', 'sparc', 'tables.json'))
    if not os.path.exists(os.path.join(TREAT, 'detailed.json')):
        sys.exit(f'treatment detailed.json missing at {TREAT} (run still going?)')
    bt, bk = score_side(BASE, schema)
    tt, tk = score_side(TREAT, schema)
    json.dump(_cache, open(CACHE_PATH, 'w'))
    common = [k for k in bk if k in set(tk)]
    b_qm, b_im, b_cats = summ('BASELINE ', {k: bt[k] for k in bt if k[0] in common}, common)
    t_qm, t_im, t_cats = summ('PROJ_CONV', {k: tt[k] for k in tt if k[0] in common}, common)

    fixed, broken = [], []
    for k in bt:
        if k in tt:
            if not bt[k]['ts'] and tt[k]['ts']:
                fixed.append((k, bt[k]['cat']))
            elif bt[k]['ts'] and not tt[k]['ts']:
                broken.append((k, tt[k]['cat']))
    print(f'\n=== TS flips ===')
    print(f'  fixed  {len(fixed)}: {Counter(c for _, c in fixed)}')
    print(f'  broken {len(broken)}: {Counter(c for _, c in broken)}')

    bp, tp = b_cats.get('projection_only', 0), t_cats.get('projection_only', 0)
    drop = 1 - tp / max(bp, 1)
    net = t_qm - b_qm
    verdict = 'PASS' if (drop >= 1/3 and net > 0) else 'FAIL'
    print(f'\n=== H2 FULL-DEV GATE (TS) ===')
    print(f'  projection_only TS-fails: {bp} -> {tp}  (drop {100*drop:.0f}%, need >=33%)')
    print(f'  QM-TS delta {net:+.4f}  ({100*net:+.2f}pp)   IM-TS delta {t_im - b_im:+.4f}')
    print(f'  net turns fixed-broken: {len(fixed)-len(broken):+d}')
    print(f'  -> {verdict}')


if __name__ == '__main__':
    main()
