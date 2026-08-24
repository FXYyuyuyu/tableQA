#!/usr/bin/env python3
"""e025: trigger + type-conditioned TARGETED REGENERATION — the last link of the user's chain.

e024 gave: supervised trigger (dev AUC 0.711; top-20% = 54% precision) and error typing
(projection 0.81 / aggregate 0.92). This tests whether that knowledge can REPAIR.

Differs from every historically-dead regen in two ways never tested together:
  * the fired set is SUPERVISED-clean (54% wrong vs 28% base), not a blind sweep;
  * the regen instruction is CLASS-CONDITIONED (the predicted edit class from S3), not generic
    "check your answer" (which produced self-preservation copies).

Per fired turn: rebuild the EXACT original prompt (same predicted history from the trace), append
one guidance line for the predicted class, regenerate once at temp 0 (think on).

PRE-REGISTERED acceptance policy (deterministic evidence, the only surviving mechanism class):
  ACCEPT regen iff it executes ok AND returns non-empty on the main DB; else keep the original.
PRE-REGISTERED gate: net (fixed - broken) >= +8 turns (~+0.67pp) under this policy
  -> wire into the stack; 0 < net < 8 -> marginal; net <= 0 -> the repair wall is independent
  of the trigger wall (predictable-but-unrepairable — first-class finding).
Other policies (always-accept / accept-if-different / pair-oracle) reported as DIAGNOSTICS only.

Usage: PYTHONPATH=src:. .../python src/experiments/e025_targeted_regen/run.py [--fire-frac 0.2]
"""
import argparse
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), 'src'))
sys.path.insert(0, os.path.join(os.getcwd(), 'src/experiments/e024_error_mining'))

import numpy as np

from mine import features, load_run, main_db_correct, edit_classes, train_logreg
from t2sql import executor
from t2sql.genutil import ex_correct

TRAIN_RUN = 'src/runs/e024_train_mining'
DEV_RUN = 'src/runs/e017_think_qwen'
OUT = 'src/experiments/e025_targeted_regen/regen_results.jsonl'

GUIDE = {
    'E_projection': ('CAUTION: on this turn your most likely failure mode is the SELECT projection '
                     '(wrong columns; * vs named columns; missing or extra columns). Re-derive the '
                     'projection strictly from the question and the dialogue: a whole-entity '
                     'question selects * ; a refine follow-up keeps the previous projection; '
                     'explicitly named attributes select only those columns.'),
    'E_predicate_col': ('CAUTION: on this turn your most likely failure mode is a WHERE condition '
                        'placed on the WRONG COLUMN. Re-check which schema column each condition in '
                        'the question actually refers to (consider similar column names across '
                        'tables) before writing the SQL.'),
    'E_join_tables': ('CAUTION: on this turn your most likely failure mode is the table set / '
                      'joins (a missing or extra table, or joining when a single table suffices). '
                      'Re-derive which tables are truly required by the question.'),
    'E_aggregate': ('CAUTION: on this turn your most likely failure mode is the aggregate '
                    '(COUNT/SUM/AVG/MAX/MIN choice, its argument, or whether an aggregate is '
                    'needed at all). Re-check what quantity the question asks for.'),
}
GENERIC = ('CAUTION: this turn is high-risk for an interpretation error. Re-read the question and '
           'the dialogue history carefully before writing the SQL.')
TOP_CLASSES = list(GUIDE)


def fit_models():
    rows = load_run(TRAIN_RUN)
    feats, y, err_feats, err_cls = [], [], [], []
    for t, prev_sql in rows:
        ok = main_db_correct(t['pred_sql'], t['gold'], t['db_id'])
        if ok is None:
            continue
        f = features(t, prev_sql)
        feats.append(f)
        y.append(0.0 if ok else 1.0)
        if not ok:
            err_feats.append(f)
            err_cls.append(edit_classes(t['pred_sql'], t['gold']))
    fkeys = sorted(feats[0])
    X = np.array([[f[k] for k in fkeys] for f in feats])
    yv = np.array(y)
    mu, sd = X.mean(0), X.std(0) + 1e-9
    w, b = train_logreg((X - mu) / sd, yv)
    typing = {}
    Xe = np.array([[f[k] for k in fkeys] for f in err_feats])
    for c in TOP_CLASSES:
        yc = np.array([1.0 if c in cs else 0.0 for cs in err_cls])
        mu2, sd2 = Xe.mean(0), Xe.std(0) + 1e-9
        w2, b2 = train_logreg((Xe - mu2) / sd2, yc)
        typing[c] = (mu2, sd2, w2, b2)
    return fkeys, (mu, sd, w, b), typing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fire-frac', type=float, default=0.2)
    a = ap.parse_args()

    print('fitting trigger + typing on train errors...')
    fkeys, (mu, sd, w, b), typing = fit_models()

    dev_rows = load_run(DEV_RUN)
    X = np.array([[features(t, p)[k] for k in fkeys] for t, p in dev_rows])
    scores = ((X - mu) / sd) @ w + b
    k = int(a.fire_frac * len(dev_rows))
    thresh = np.sort(scores)[-k]
    fired_idx = [i for i in range(len(dev_rows)) if scores[i] >= thresh][:k]
    print(f'dev turns {len(dev_rows)}, fired {len(fired_idx)} (top {100*a.fire_frac:.0f}%)')

    # predicted class per fired turn
    def predict_class(f):
        best, bp = None, -1e9
        x = np.array([f[k] for k in fkeys])
        for c, (mu2, sd2, w2, b2) in typing.items():
            p = float(((x - mu2) / sd2) @ w2 + b2)
            if p > bp:
                best, bp = c, p
        return best

    # rebuild prompts and regenerate
    from mtsql.config import RunConfig
    from mtsql.gen.prompt import make_prompter
    from mtsql.llm.client import LLMClient
    from mtsql.gen.parser import structured_postprocess
    from mtsql.schema.value_index import build_value_map, snap_literals
    from mtsql.common import db_path as db_path_fn
    cfg = RunConfig.from_yaml('src/configs/e017_think_qwen.yaml')
    cfg.run_name = 'e025_tmp'
    os.makedirs(cfg.run_dir, exist_ok=True)
    prompter = make_prompter(cfg)
    llm = LLMClient(cfg.model, cfg.base_url, cfg.api_key, think=True)

    # per-dialog turn responses for history rebuild
    hist = defaultdict(dict)
    for t, _ in dev_rows:
        hist[t['dialog_id']][t['turn_id']] = t

    def regen(t, guide):
        inter = []
        for j in range(t['turn_id']):
            pt = hist[t['dialog_id']][j]
            inter.append({'utterance': pt['question'], 'query': pt['response']})
        inter.append({'utterance': t['question']})
        msgs = prompter.build(t['db_id'], inter)
        msgs[-1]['content'] += '\n\n' + guide
        resp = llm.chat(msgs, max_tokens=cfg.max_tokens)
        vdb = db_path_fn(cfg.dataset, t['db_id'], testsuite=True)
        sql = structured_postprocess(resp, vdb)
        sql = snap_literals(sql, build_value_map(db_path_fn(cfg.dataset, t['db_id'])))
        return sql

    from concurrent.futures import ThreadPoolExecutor
    jobs = []
    for i in fired_idx:
        t, p = dev_rows[i]
        cls = predict_class(features(t, p))
        jobs.append((t, GUIDE.get(cls, GENERIC), cls))

    def work(job):
        t, guide, cls = job
        try:
            return regen(t, guide)
        except Exception as e:
            print(f'regen failed {t["dialog_id"]}-{t["turn_id"]}: {str(e)[:80]}')
            return ''
    print(f'regenerating {len(jobs)} turns (temp 0, think, class-conditioned)...')
    with ThreadPoolExecutor(max_workers=16) as pool:
        regens = list(pool.map(work, jobs))

    # ---- offline policy scoring (official test-suite EX) ----
    results = []
    for (t, guide, cls), new_sql in zip(jobs, regens):
        orig_ok = ex_correct(t['pred_sql'], t['gold'], t['db_id'])
        new_ok = ex_correct(new_sql, t['gold'], t['db_id']) if new_sql else False
        ex = executor.run(new_sql, t['db_id']) if new_sql else None
        results.append({'dialog_id': t['dialog_id'], 'turn_id': t['turn_id'], 'db': t['db_id'],
                        'q': t['question'], 'cls': cls, 'orig_sql': t['pred_sql'],
                        'new_sql': new_sql, 'orig_ok': bool(orig_ok), 'new_ok': bool(new_ok),
                        'new_exec_ok': bool(ex and ex.status == 'ok' and ex.n_rows > 0),
                        'changed': bool(new_sql) and ' '.join(new_sql.lower().split()) !=
                                   ' '.join(t['pred_sql'].lower().split())})
    with open(OUT, 'w', encoding='utf-8') as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')

    n = len(results)
    fw = sum(not r['orig_ok'] for r in results)
    print(f'\nfired {n}: orig wrong {fw} ({100*fw/n:.0f}% precision — e024 predicted 54%)')
    def policy(name, accept):
        fx = br = 0
        for r in results:
            take = accept(r) and r['changed']
            ok = r['new_ok'] if take else r['orig_ok']
            fx += (ok and not r['orig_ok'])
            br += (r['orig_ok'] and not ok)
        print(f'  {name:34s} FIXED {fx:3d}  BROKEN {br:3d}  NET {fx-br:+d} '
              f'({100*(fx-br)/1203:+.2f}pp on full dev)')
        return fx - br
    print('\n=== PRE-REGISTERED policy ===')
    net = policy('P* accept iff regen exec-ok&nonempty', lambda r: r['new_exec_ok'])
    print('=== diagnostics ===')
    policy('always accept', lambda r: True)
    policy('pair-oracle (upper bound)', None) if False else None
    orc = sum(max(r['orig_ok'], r['new_ok']) for r in results) - sum(r['orig_ok'] for r in results)
    print(f'  {"pair-oracle (upper bound)":34s} +{orc} turns achievable at perfect acceptance')
    per_cls = defaultdict(lambda: [0, 0, 0])
    for r in results:
        c = per_cls[r['cls'] or 'generic']
        c[0] += 1
        take = r['new_exec_ok'] and r['changed']
        ok = r['new_ok'] if take else r['orig_ok']
        c[1] += (ok and not r['orig_ok']); c[2] += (r['orig_ok'] and not ok)
    print('\nper predicted class (P*):')
    for c, (nn, fx, br) in sorted(per_cls.items()):
        print(f'  {c:18s} fired {nn:3d}  fixed {fx:2d}  broken {br:2d}  net {fx-br:+d}')
    print(f'\nGATE net >= +8: {"PASS -> wire into stack" if net >= 8 else ("marginal" if net > 0 else "FAIL -> repair wall independent of trigger wall")}')


if __name__ == '__main__':
    main()
