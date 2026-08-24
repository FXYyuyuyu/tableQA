#!/usr/bin/env python3
"""
Oracle analysis for error cascade quantification in multi-turn Text-to-SQL.

Analysis A (no API): correlation between turn-0 correctness and turn-1+ correctness.
Analysis B (--run_oracle): replace turn-0 pred with gold SQL, re-evaluate.

Usage:
    python scripts/oracle_analysis.py              # A only (fast)
    python scripts/oracle_analysis.py --run_oracle # A + B (runs evaluator, ~30s)
"""

import json
import os
import sys
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

LOG_DIR = 'log/sparc/deepseek-v4-pro__seed_42__eot_pf__content_3__db_4__shot_per_db_4__coe'
DEV_PATH = 'data/sparc/dev.json'
TABLE_PATH = 'data/sparc/tables.json'
DB_TESTSUITE_DIR = 'data/sparc/database-testsuite'

BASELINE = {'qm_ex': 0.731, 'im_ex': 0.531,
            'turn_ex': {'1': 0.754, '2': 0.751, '3': 0.685, '4': 0.670}}


def load_ex_fail_set(errors_path):
    with open(errors_path, encoding='utf-8') as f:
        errors = json.load(f)
    return {(e['dialog_id'], e['turn_id']) for e in errors if e.get('ex_fail', False)}


def cascade_correlation_analysis(detailed, ex_fails):
    """
    For each dialog with ≥2 turns, check:
      - Is turn-0 EX correct?
      - What is the EX pass rate for turns 1, 2, 3+?
    Compute separately for "turn-0 pass" vs "turn-0 fail" groups.
    """
    groups = {
        'turn0_pass': {t: {'pass': 0, 'total': 0} for t in range(1, 5)},
        'turn0_fail': {t: {'pass': 0, 'total': 0} for t in range(1, 5)},
    }
    per_dialog = []

    for dialog_id_str, dialog in detailed.items():
        dialog_id = int(dialog_id_str)
        turns = dialog['turns']
        if len(turns) < 2:
            continue

        turn0_fail = (dialog_id, 0) in ex_fails
        grp = 'turn0_fail' if turn0_fail else 'turn0_pass'

        dialog_info = {
            'dialog_id': dialog_id,
            'db_id': dialog['db_id'],
            'n_turns': len(turns),
            'turn0_ex_fail': turn0_fail,
            'subsequent_ex_pass': [],
        }
        for t in turns:
            tid = t['turn_id']
            if tid == 0:
                continue
            ex_pass = (dialog_id, tid) not in ex_fails
            dialog_info['subsequent_ex_pass'].append({'turn_id': tid, 'ex_pass': ex_pass})
            bucket = min(tid, 4)
            groups[grp][bucket]['total'] += 1
            if ex_pass:
                groups[grp][bucket]['pass'] += 1

        per_dialog.append(dialog_info)

    stats = {}
    for grp, buckets in groups.items():
        n_dialogs = sum(
            1 for d in per_dialog
            if d['turn0_ex_fail'] == (grp == 'turn0_fail') and d['n_turns'] >= 2
        )
        stats[grp] = {'n_dialogs': n_dialogs}
        for t, cnts in buckets.items():
            if cnts['total'] > 0:
                stats[grp][f'turn{t}_ex_rate'] = cnts['pass'] / cnts['total']
                stats[grp][f'turn{t}_counts'] = cnts

    return stats, per_dialog


def build_oracle_pred_sql(detailed, dev, output_path):
    """
    oracle_pred.sql: turn-0 = gold SQL, turns 1+ = original predictions.
    """
    lines = []
    for i, example in enumerate(dev):
        dialog_preds = []
        for j, turn in enumerate(example['interaction']):
            if j == 0:
                # replace with gold
                gold = ' '.join(turn['query'].strip('\t ;').split())
                dialog_preds.append(gold)
            else:
                if str(i) in detailed and j < len(detailed[str(i)]['turns']):
                    pred = detailed[str(i)]['turns'][j]['pred'] or 'SELECT *'
                else:
                    pred = 'SELECT *'
                dialog_preds.append(pred)
        lines.append('\n'.join(dialog_preds))

    content = '\n\n'.join(lines)
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(content)
    n_sessions = content.count('\n\n') + 1
    print(f'Oracle pred.sql → {output_path}  ({n_sessions} sessions)')
    return output_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run_oracle', action='store_true',
                        help='run oracle-turn-0 evaluation (requires evaluator, ~30s)')
    parser.add_argument('--log_dir', default=LOG_DIR)
    args = parser.parse_args()

    errors_path = os.path.join(args.log_dir, 'errors.json')
    detailed_path = os.path.join(args.log_dir, 'detailed.json')

    with open(DEV_PATH, encoding='utf-8') as f:
        dev = json.load(f)
    with open(detailed_path, encoding='utf-8') as f:
        detailed = json.load(f)

    ex_fails = load_ex_fail_set(errors_path)
    print(f'EX fail pairs loaded: {len(ex_fails)}\n')

    # ---- Analysis A: Cascade Correlation ----
    print('=== Analysis A: Error Cascade Correlation ===')
    stats, per_dialog = cascade_correlation_analysis(detailed, ex_fails)

    for grp in ['turn0_pass', 'turn0_fail']:
        s = stats[grp]
        label = 'Turn-0 PASS' if grp == 'turn0_pass' else 'Turn-0 FAIL'
        print(f'\n{label} group ({s["n_dialogs"]} dialogs with ≥2 turns):')
        for t in range(1, 5):
            key = f'turn{t}_ex_rate'
            if key in s:
                cnts = s[f'turn{t}_counts']
                print(f'  Turn-{t} EX pass rate: {s[key]*100:.1f}%  '
                      f'({cnts["pass"]}/{cnts["total"]})')

    # cascade gap
    gap_t1 = None
    if 'turn1_ex_rate' in stats['turn0_pass'] and 'turn1_ex_rate' in stats['turn0_fail']:
        gap_t1 = (stats['turn0_pass']['turn1_ex_rate'] -
                  stats['turn0_fail']['turn1_ex_rate']) * 100
        print(f'\nCascade gap at Turn-1: {gap_t1:+.1f}pp'
              f'  (turn-0 fail drags turn-1 down by {abs(gap_t1):.1f}pp)')

    output = {
        'baseline': BASELINE,
        'cascade_correlation': stats,
        'cascade_gap_turn1_pp': gap_t1,
        'per_dialog': per_dialog,
    }

    # ---- Analysis B: Oracle-Turn-0 Experiment ----
    if args.run_oracle:
        print('\n=== Analysis B: Oracle-Turn-0 Experiment ===')
        oracle_pred_path = os.path.join(args.log_dir, 'oracle_pred.sql')
        oracle_dev_txt = os.path.join(args.log_dir, 'oracle_dev.txt')

        build_oracle_pred_sql(detailed, dev, oracle_pred_path)

        from eval.evaluator import Evaluator
        print('Running test-suite evaluation...')
        evaluator = Evaluator(TABLE_PATH, DB_TESTSUITE_DIR)
        oracle_em, oracle_ex = evaluator.accuracy(oracle_pred_path, dev, oracle_dev_txt, etype='all')

        print(f'\nOracle-Turn-0 results:')
        print(f'  QM-EM: {oracle_em*100:.1f}%  (baseline ~55.4%,  Δ={oracle_em-0.554:+.3f})')
        print(f'  QM-EX: {oracle_ex*100:.1f}%  (baseline 73.1%,   Δ={oracle_ex-0.731:+.3f})')
        print(f'\n  IM-EX (joint_all): see {oracle_dev_txt}')

        output['oracle_turn0'] = {'qm_em': oracle_em, 'qm_ex': oracle_ex,
                                  'dev_txt': oracle_dev_txt}
    else:
        print('\nTip: add --run_oracle to also compute oracle-turn-0 QM/IM metrics (~30s)')

    out_path = os.path.join(args.log_dir, 'cascade_analysis.json')
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(f'\nResults saved → {out_path}')


if __name__ == '__main__':
    main()
