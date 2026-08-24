#!/usr/bin/env python3
"""e022c: apply R1+R2 post-hoc to a run's predictions and re-score OFFICIALLY (both口径).

Post-hoc = exactly the setting the repairs were measured in (traces/history untouched), so the
offline net (+0.5pp) transfers 1:1. Writes pred_repaired.sql + metrics_repaired.json next to the
run's originals; never overwrites them.

Usage: .../python src/experiments/e022_constraint_audit/apply_posthoc.py --run src/runs/e017_think_qwen
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), 'src'))
sys.path.insert(0, os.path.join(os.getcwd(), 'src/experiments/e022_constraint_audit'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--dataset', default='sparc')
    a = ap.parse_args()

    from audit import load_schema
    from repair import repair_join, repair_value, full_support, train_join_support
    SCH = load_schema(a.dataset)
    tsup = train_join_support(a.dataset, SCH)

    turns = [json.loads(l) for l in open(f'{a.run}/traces.jsonl', encoding='utf-8') if l.strip()]
    n_r1 = n_r2 = 0
    by_dlg = {}
    for t in turns:
        db, sql = t['db_id'], t['pred_sql']
        db_path = os.path.join('data', a.dataset, 'database', db, db + '.sqlite')
        s1, _, _ = repair_join(sql, SCH[db], full_support(db, SCH[db], tsup))
        if s1:
            sql = s1; n_r1 += 1
        s2, _, _ = repair_value(sql, db_path)
        if s2:
            sql = s2; n_r2 += 1
        by_dlg.setdefault(int(t['dialog_id']), {})[t['turn_id']] = sql
    print(f'rewrites: R1 join {n_r1}, R2 value {n_r2}  (of {len(turns)} turns)')

    pred_path = f'{a.run}/pred_repaired.sql'
    with open(pred_path, 'w', encoding='utf-8') as f:
        for i in range(max(by_dlg) + 1):
            if i > 0:
                f.write('\n')
            for j in sorted(by_dlg.get(i, {})):
                s = by_dlg[i][j]
                f.write((s if s.strip() else 'SELECT *') + '\n')

    # official evaluation, both口径 (mirrors mtsql.evaluation.official but with our pred path)
    from mtsql.common import bootstrap_paths, dataset_dir
    bootstrap_paths()
    from mtsql.evaluation.official import _parse_im
    from mtsql.data.loader import load_dialogues
    from util.example import Example
    Example.configuration(a.dataset)
    dev = load_dialogues(a.dataset, 'dev')
    out = {}
    for tag, db_dir in (('ts', 'database-testsuite'), ('ex', 'database')):
        Example.evaluator.change_database(os.path.join(dataset_dir(a.dataset), db_dir))
        rpt = f'{a.run}/dev_{tag}_repaired.txt'
        qm_em, qm_exec = Example.evaluator.accuracy(pred_path, dev, rpt, etype='all')
        im_em, im_exec = _parse_im(rpt)
        out[tag] = {'qm_em': round(qm_em, 4), f'qm_{tag}': round(qm_exec, 4),
                    'im_em': im_em, f'im_{tag}': im_exec}
    out['rewrites'] = {'r1_join': n_r1, 'r2_value': n_r2}
    json.dump(out, open(f'{a.run}/metrics_repaired.json', 'w'), indent=2)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
