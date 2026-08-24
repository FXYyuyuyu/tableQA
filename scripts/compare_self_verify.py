#!/usr/bin/env python3
"""
[NEW] Side-by-side comparison of two self-verify runs (e.g. same-model self-check
vs a stronger judge model).  Reads the per-sample result files produced by
scripts/self_verify_experiment.py and prints the confusion-matrix metrics for each
model in one table, so you can see whether errors are 'undetectable' or just a
same-model blind spot.

Usage:
    python scripts/compare_self_verify.py \
        --files log/.../self_verify_results__deepseek-v4-pro.json \
                log/.../self_verify_results__deepseek-reasoner.json
"""
import argparse
import json
import os
from collections import Counter

BASE_FAIL, BASE_PASS, N_TURNS = 316, 879, 1195


def metrics(results):
    err = [r for r in results if r['is_ex_fail']]
    ok = [r for r in results if not r['is_ex_fail'] and r['orig_ex_pass']]
    flagged_err = [r for r in err if r['flagged']]
    repaired = [r for r in err if r['flagged'] and r['final_ex_pass']]
    false_flag = [r for r in ok if r['flagged']]
    broken = [r for r in ok if r['flagged'] and not r['final_ex_pass']]
    rep_rate = len(repaired) / len(err) if err else 0
    brk_rate = len(broken) / len(ok) if ok else 0
    return {
        'n_err': len(err), 'n_ok': len(ok),
        'recall': len(flagged_err) / len(err) if err else 0,
        'fix_of_flag': len(repaired) / len(flagged_err) if flagged_err else 0,
        'repaired': len(repaired), 'rep_rate': rep_rate,
        'false_flag': len(false_flag) / len(ok) if ok else 0,
        'broken': len(broken), 'brk_rate': brk_rate,
        'proj_net': rep_rate * BASE_FAIL - brk_rate * BASE_PASS,
        'types': Counter(t for r in flagged_err for t in r['flagged_types']),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--files', nargs='+', required=True)
    a = ap.parse_args()

    runs = []
    for f in a.files:
        with open(f, encoding='utf-8') as fh:
            runs.append((os.path.basename(f).replace('self_verify_results__', '').replace('.json', ''),
                         metrics(json.load(fh))))

    rows = [
        ('samples (err/ok)', lambda m: f"{m['n_err']}/{m['n_ok']}"),
        ('detection recall (err flagged)', lambda m: f"{m['recall']*100:.1f}%"),
        ('  of flagged -> real fix', lambda m: f"{m['fix_of_flag']*100:.1f}%"),
        ('NET repaired (count)', lambda m: f"+{m['repaired']}"),
        ('false-flag rate (ok flagged)', lambda m: f"{m['false_flag']*100:.1f}%"),
        ('  of flagged -> broken', lambda m: f"{m['brk_rate']*100:.1f}%"),
        ('NET broken (count)', lambda m: f"-{m['broken']}"),
        ('PROJECTED net EX turns', lambda m: f"{m['proj_net']:+.0f}"),
        ('PROJECTED net EX pp', lambda m: f"{m['proj_net']/N_TURNS*100:+.2f}pp"),
    ]
    w = 34
    header = 'METRIC'.ljust(w) + ''.join(name[:20].ljust(22) for name, _ in runs)
    print('\n' + header)
    print('-' * len(header))
    for label, fn in rows:
        print(label.ljust(w) + ''.join(fn(m).ljust(22) for _, m in runs))
    print('\nError types assigned (on flagged EX-fail):')
    for name, m in runs:
        print(f'  {name}: {dict(m["types"])}')


if __name__ == '__main__':
    main()
