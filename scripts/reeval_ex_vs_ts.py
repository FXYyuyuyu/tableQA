#!/usr/bin/env python3
"""Re-evaluate an existing pred.sql on single-DB (EX) vs test-suite multi-DB (TS) to settle whether
the on-disk 0.731 was EX or TS. Uses the SAME official evaluator, only the db_dir differs.

Usage: python scripts/reeval_ex_vs_ts.py --mode ex   (fast, single db)
       python scripts/reeval_ex_vs_ts.py --mode ts   (slow, testsuite multi-db)
"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from util.example import Example

RUN = 'log/sparc/deepseek-v4-pro__seed_42__eot_pf__content_3__db_4__shot_per_db_4__coe'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['ex', 'ts'], required=True)
    ap.add_argument('--pred', default=os.path.join(RUN, 'pred.sql'))
    a = ap.parse_args()
    Example.configuration('sparc')
    dev = Example.load_dataset('sparc', 'dev')
    if a.mode == 'ts':
        Example.use_database_testsuite()
        db_kind = 'database-testsuite (multi-perturbed = TS)'
    else:
        db_kind = 'database (single db = EX)'
    out = os.path.join(RUN, f'reeval_{a.mode}.txt')
    n_turns = sum(len(e['interaction']) for e in dev)
    n_pred = sum(1 for l in open(a.pred) if l.strip())
    print(f'mode={a.mode}  db_dir={Example.evaluator.db_dir}')
    print(f'  {db_kind}\n  dev dialogs={len(dev)} turns={n_turns}  pred non-blank lines={n_pred}')
    em, ex = Example.evaluator.accuracy(a.pred, dev, out, etype='all')
    print(f'\n==> {a.mode.upper()}  QM  EM/EXEC = {em:.4f} / {ex:.4f}')
    # pull IM (joint_all) from the written file
    for k, ln in enumerate(open(out, encoding='utf-8').read().splitlines()):
        if ln.strip().startswith('execution'):
            import re
            toks = re.findall(r'[\d.]+', ln)
            if toks:
                print(f'    IM (joint_all) EXEC = {toks[-1]}')
            break
    print(f'  full report -> {out}')


if __name__ == '__main__':
    main()
