#!/usr/bin/env python3
"""Falsifiable audit: for EVERY dev turn (pred from the base CoE run), on the SINGLE prediction
(cheapest possible — no second model, no sampling), measure:
  (1) which LOW-COST deterministic DETECTION signal fires (exec-error / empty / value-out-of-domain
      / projection-cue / agg-malformed), with recall on EX-fail turns AND fire-rate on EX-pass turns
      (=false-alarm, the cost side);
  (2) per v2 error class, what fraction is flagged by ANY cheap signal;
  (3) which errors are DETERMINISTICALLY REPAIRABLE — actually APPLY value-snap and projection->
      convention rewrites and re-check official EX vs gold (真修, not assumed).

This turns "which errors are detectable & repairable, at what proportion & cost" into numbers.
Single-DB EX labels (fast, local). Usage: python scripts/detect_repair_audit.py [--dataset sparc]
"""
import argparse, json, os, sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sqlglot
from sqlglot import exp
from t2sql import executor, state as state_mod, schema as schema_mod, potentials, dbcontent
from t2sql.genutil import ex_correct as _ex_ts     # test-suite; we override db below for single-db
from eval.exec_eval import eval_exec_match

RUN = 'deepseek-v4-pro__seed_42__eot_pf__content_3__db_4__shot_per_db_4__coe'

# import the v2 classifier
import importlib.util
_spec = importlib.util.spec_from_file_location(
    'aet', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'analyze_error_types.py'))
aet = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(aet)


def ex_correct_single(sql, gold, db_path):
    if not sql:
        return False
    try:
        return eval_exec_match(db=db_path, p_str=sql, g_str=gold, plug_value=False,
                               keep_distinct=False, progress_bar_for_each_datapoint=False) == 1
    except Exception:
        return False


def force_star(sql):
    """Rewrite the outer SELECT projection to `*` (projection-convention repair)."""
    try:
        ast = sqlglot.parse_one(sql.replace('"', "'"), read='sqlite')
    except Exception:
        return sql
    root = ast.find(exp.Select)
    if root is None:
        return sql
    root.set('expressions', [exp.Star()])
    return root.sql(dialect='sqlite')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='sparc')
    a = ap.parse_args()
    log_dir = os.path.join('log', a.dataset, RUN)
    detailed = json.load(open(os.path.join(log_dir, 'detailed.json'), encoding='utf-8'))
    schema_v2 = aet.build_schema(os.path.join('data', a.dataset, 'tables.json'))
    SCH = schema_mod.load()
    db_root = os.path.join('data', a.dataset, 'database')

    sig_names = ['exec_err', 'empty', 'value_dom', 'proj_cue', 'agg_bad']
    rec = {s: [0, 0] for s in sig_names}         # [fire_on_fail, fire_on_pass]
    n_fail = n_pass = 0
    class_cnt = Counter()
    class_detected = Counter()                    # error flagged by ANY cheap signal
    # deterministic repair tallies
    snap_applicable = snap_fixed = 0
    proj_applicable = proj_fixed = 0

    for did, dlg in detailed.items():
        db = dlg['db_id']
        db_path = os.path.join(db_root, db, db + '.sqlite')
        sch = SCH.get(db, {})
        for t in dlg['turns']:
            pred, gold = t['pred'], t['gold']
            ok = ex_correct_single(pred, gold, db_path)
            ex = executor.run(pred, db)
            st = state_mod.extract(pred, ex)
            sig = {
                'exec_err': ex.status != 'ok',
                'empty':    ex.status == 'ok' and ex.n_rows == 0,
                'value_dom': potentials.phi_domain(st, db, sch) > 0,
                'proj_cue':  potentials.phi_proj(t['utterance'], st) > 0,
                'agg_bad':   potentials.phi_agg_group(st) > 0,
            }
            fired_any = any(sig.values())
            if ok:
                n_pass += 1
                for s in sig_names:
                    rec[s][1] += sig[s]
            else:
                n_fail += 1
                for s in sig_names:
                    rec[s][0] += sig[s]
                c = aet.classify({'db_id': db, 'pred': pred, 'gold': gold}, schema_v2)
                class_cnt[c['cat']] += 1
                if fired_any:
                    class_detected[c['cat']] += 1
                # deterministic repair attempts
                if c['cat'] == 'value_only' or sig['value_dom']:
                    snapped = dbcontent.snap_literals(pred, db, sch)
                    if snapped != pred:
                        snap_applicable += 1
                        if ex_correct_single(snapped, gold, db_path):
                            snap_fixed += 1
                if c['cat'] == 'projection_only':
                    starred = force_star(pred)
                    if starred != pred:
                        proj_applicable += 1
                        if ex_correct_single(starred, gold, db_path):
                            proj_fixed += 1

    N = n_fail + n_pass
    print(f'\ndataset={a.dataset}  turns={N}  EX-fail={n_fail} ({100*n_fail/N:.1f}%)  EX-pass={n_pass}\n')
    print('=== (1) low-cost detection signals on the SINGLE pred ===')
    print(f'  {"signal":<11}{"fail-recall":>14}{"pass-fire(FA)":>16}{"precision":>11}{"lift":>7}')
    for s in sig_names:
        ff, fp = rec[s]
        recall = ff / n_fail
        fa = fp / n_pass
        prec = ff / (ff + fp) if (ff + fp) else 0
        base = n_fail / N
        print(f'  {s:<11}{ff:>4}/{n_fail:<4}{100*recall:4.0f}%{fp:>5}/{n_pass:<5}{100*fa:4.0f}%'
              f'{100*prec:>9.0f}%{prec/base if base else 0:6.2f}')
    # union
    # recompute union recall/fa
    print('\n=== (2) error class x cheap detectability ===')
    order = ['schema_table', 'schema_col', 'projection_only', 'value_only', 'logic_other', 'parse_fail']
    for c in order:
        if class_cnt[c]:
            d = class_detected[c]
            print(f'  {c:<16} {class_cnt[c]:3d} ({100*class_cnt[c]/n_fail:4.1f}%)   '
                  f'flagged-by-any-signal {d}/{class_cnt[c]} ({100*d/class_cnt[c]:3.0f}%)')

    print('\n=== (3) DETERMINISTIC repair actually applied (re-checked vs gold, single-db EX) ===')
    print(f'  value-snap:            applicable {snap_applicable}, FIXED {snap_fixed}')
    print(f'  projection->SELECT *:  applicable {proj_applicable}, FIXED {proj_fixed}')
    total_det_fix = snap_fixed + proj_fixed
    print(f'  => deterministic repair recovers {total_det_fix} turns = '
          f'+{100*total_det_fix/N:.1f}pp QM ceiling (before false-repair cost)')


if __name__ == '__main__':
    main()
