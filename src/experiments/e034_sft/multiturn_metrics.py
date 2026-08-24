#!/usr/bin/env python3
"""e034 eval: multi-turn metrics for the pre-registered layer-2 gates (zero GPU; runs on any run's
traces.jsonl). Compares an SFT run against a baseline run on the axes gold-SFT structurally can't
win: cascade, IM-vs-QM lift, and post-error recovery.

  cascade coefficient = P(turn wrong | prev turn wrong) / P(turn wrong | prev turn right)
  recovery rate       = P(turn correct | prev turn wrong)   (higher = better error recovery)
  IM                  = interaction match (all turns in a dialog correct)

Usage: PYTHONPATH=src:. python src/experiments/e034_sft/multiturn_metrics.py \
          --run src/runs/sft_b1_eval --base src/runs/sft_b0_eval
"""
import argparse
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.getcwd())
from t2sql.genutil import ex_correct


def load(path):
    by = defaultdict(dict)
    for l in open(f'{path}/traces.jsonl', encoding='utf-8'):
        t = json.loads(l)
        by[t['dialog_id']][t['turn_id']] = t
    return by


def metrics(by):
    qm_ok = qm_n = 0
    im_ok = im_n = 0
    n_aw = w_aw = 0        # after-wrong
    n_ar = w_ar = 0        # after-right
    corr = {}
    for did, turns in by.items():
        ok_all = True
        for j in sorted(turns):
            t = turns[j]
            c = ex_correct(t['pred_sql'], t['gold'], t['db_id'])
            corr[(did, j)] = c
            qm_ok += c; qm_n += 1
            ok_all = ok_all and c
        im_ok += ok_all; im_n += 1
    for did, turns in by.items():
        for j in sorted(turns):
            if j == 0:
                continue
            prev = corr.get((did, j - 1))
            cur = corr.get((did, j))
            if prev:
                n_ar += 1; w_ar += (not cur)
            else:
                n_aw += 1; w_aw += (not cur)
    p_ww = w_aw / max(n_aw, 1)
    p_wr = w_ar / max(n_ar, 1)
    return {
        'QM': qm_ok / max(qm_n, 1), 'IM': im_ok / max(im_n, 1),
        'cascade': p_ww / max(p_wr, 1e-9),
        'recovery': 1 - p_ww,           # P(correct | prev wrong)
        'p_wrong_after_wrong': p_ww, 'p_wrong_after_right': p_wr,
        'n_after_wrong': n_aw,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--base', required=True)
    a = ap.parse_args()
    mr, mb = metrics(load(a.run)), metrics(load(a.base))
    print(f'{"metric":22s} {"BASE(B0)":>10s} {"RUN(B1)":>10s} {"delta":>9s}')
    for k in ['QM', 'IM', 'cascade', 'recovery', 'p_wrong_after_wrong']:
        d = mr[k] - mb[k]
        print(f'{k:22s} {mb[k]:10.4f} {mr[k]:10.4f} {d:+9.4f}')
    print()
    # pre-registered layer-2 gates
    qm_lift = mr['QM'] - mb['QM']
    im_lift = mr['IM'] - mb['IM']
    g_cascade = mr['cascade'] < mb['cascade'] * 0.85
    g_im = im_lift > qm_lift
    g_recov = (mr['recovery'] - mb['recovery']) >= 0.03
    print('=== pre-registered layer-2 gates (B1 contribution) ===')
    print(f'  G1-cascade (>=15% drop): {"PASS" if g_cascade else "FAIL"} '
          f'({mb["cascade"]:.2f} -> {mr["cascade"]:.2f})')
    print(f'  G1-IM (IM lift > QM lift): {"PASS" if g_im else "FAIL"} '
          f'(IM {100*im_lift:+.2f} vs QM {100*qm_lift:+.2f})')
    print(f'  G1-recovery (+3pp on post-error): {"PASS" if g_recov else "FAIL"} '
          f'({100*(mr["recovery"]-mb["recovery"]):+.2f}pp)')
    npass = sum([g_cascade, g_im, g_recov])
    print(f'  -> {npass}/3 gates; B1 contribution {"STANDS" if npass >= 2 else "does NOT stand"}')


if __name__ == '__main__':
    main()
