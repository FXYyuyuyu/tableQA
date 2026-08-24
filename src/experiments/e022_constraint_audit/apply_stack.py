#!/usr/bin/env python3
"""Full deterministic evidence stack, officially scored:
    e017 (think base)  ->  R1 join-FK rewrite  ->  R2 fuzzy value probe
                       ->  R3 exec-evidence routing to a second local model (e023 ds7b):
                           if the repaired SQL still execution-fails or returns empty AND the
                           B model's SQL executes non-empty, take B's.
All rules are deterministic and evidence-triggered; no LLM judge anywhere (the one mechanism
class that has survived every wall). Overlaps между R2 and R3 are resolved by construction:
R3 only fires when the repaired SQL is STILL bad.

Usage: .../python src/experiments/e022_constraint_audit/apply_stack.py \
          --run src/runs/e017_think_qwen --b src/runs/e023_ds7b_dev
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
    ap.add_argument('--run', default='src/runs/e017_think_qwen')
    ap.add_argument('--b', default='src/runs/e023_ds7b_dev')
    ap.add_argument('--dataset', default='sparc')
    a = ap.parse_args()

    from audit import load_schema
    from repair import repair_join, repair_value, full_support, train_join_support
    from t2sql import executor
    SCH = load_schema(a.dataset)
    tsup = train_join_support(a.dataset, SCH)

    bmap = {}
    for l in open(f'{a.b}/traces.jsonl', encoding='utf-8'):
        t = json.loads(l)
        bmap[(str(t['dialog_id']), t['turn_id'])] = (t['pred_sql'], t['exec'])

    turns = [json.loads(l) for l in open(f'{a.run}/traces.jsonl', encoding='utf-8') if l.strip()]
    n_r1 = n_r2 = n_r3 = 0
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
        # R3: exec-evidence routing (re-execute the repaired SQL — it may differ from trace exec)
        bent = bmap.get((str(t['dialog_id']), t['turn_id']))
        if bent:
            ex = executor.run(sql, db)
            a_bad = ex.status != 'ok' or ex.n_rows == 0
            b_sql, b_exec = bent
            if a_bad and b_exec['status'] == 'ok' and b_exec['n_rows'] > 0 and b_sql.strip():
                sql = b_sql; n_r3 += 1
        by_dlg.setdefault(int(t['dialog_id']), {})[t['turn_id']] = sql
    print(f'rewrites: R1 {n_r1}, R2 {n_r2}, R3 routed-to-B {n_r3}')

    pred_path = f'{a.run}/pred_stack.sql'
    with open(pred_path, 'w', encoding='utf-8') as f:
        for i in range(max(by_dlg) + 1):
            if i > 0:
                f.write('\n')
            for j in sorted(by_dlg.get(i, {})):
                s = by_dlg[i][j]
                f.write((s if s.strip() else 'SELECT *') + '\n')

    from mtsql.common import bootstrap_paths, dataset_dir
    bootstrap_paths()
    from mtsql.evaluation.official import _parse_im
    from mtsql.data.loader import load_dialogues
    from util.example import Example
    Example.configuration(a.dataset)
    dev = load_dialogues(a.dataset, 'dev')
    out = {'rewrites': {'r1': n_r1, 'r2': n_r2, 'r3_route': n_r3}}
    for tag, db_dir in (('ts', 'database-testsuite'), ('ex', 'database')):
        Example.evaluator.change_database(os.path.join(dataset_dir(a.dataset), db_dir))
        rpt = f'{a.run}/dev_{tag}_stack.txt'
        qm_em, qm_exec = Example.evaluator.accuracy(pred_path, dev, rpt, etype='all')
        im_em, im_exec = _parse_im(rpt)
        out[tag] = {'qm_em': round(qm_em, 4), f'qm_{tag}': round(qm_exec, 4),
                    'im_em': im_em, f'im_{tag}': im_exec}
    json.dump(out, open(f'{a.run}/metrics_stack.json', 'w'), indent=2)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
