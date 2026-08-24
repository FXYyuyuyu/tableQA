#!/usr/bin/env python3
"""e026c: retrieved REPAIR-DEMONSTRATION regen — the user's proposal, as a controlled A/B vs e025.

Identical protocol to e025 (same top-20% fired 240 turns, same pre-registered acceptance = regen
exec-ok & non-empty, same temp0+think): the ONLY change is the guidance content — instead of a
static caution ("your X is likely wrong"), we inject 2 RETRIEVED repair episodes from the model's
own TRAIN errors (matched by predicted class family + question token overlap), rendered
ABSTRACTLY (question + misreading + repair operator in words; NO foreign SQL text, dodging the
e020 form-imitation trap), ending with a conditional instruction.

GATE: net > 0 AND net > e025's -4; net >= +8 -> wire into the stack.
If this fails too, the IR exists (L1 0.218) but cannot be exploited in-context ->
the corpus goes to SFT (process supervision), e026d.

Usage: PYTHONPATH=src:. .../python src/experiments/e026_repair_ir/e026c_repair_demos.py
"""
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), 'src'))
sys.path.insert(0, os.path.join(os.getcwd(), 'src/experiments/e024_error_mining'))
sys.path.insert(0, os.path.join(os.getcwd(), 'src/experiments/e025_targeted_regen'))
sys.path.insert(0, os.path.join(os.getcwd(), 'src/experiments/e026_repair_ir'))

import numpy as np

from mine import features, load_run, main_db_correct
from mine_operators import operators
from run import fit_models, TOP_CLASSES
from t2sql import executor
from t2sql.genutil import ex_correct

TRAIN_RUN = 'src/runs/e024_train_mining'
DEV_RUN = 'src/runs/e017_think_qwen'
OUT = 'src/experiments/e026_repair_ir/e026c_results.jsonl'

FAMILY = {
    'E_projection': ('PROJ_',),
    'E_predicate_col': ('WHERE_',),
    'E_join_tables': ('TABLES_',),
    'E_aggregate': ('AGG_',),
}

MIS = {
    'PROJ_TO_STAR': ('selected specific named columns',
                     'the question asks for the whole entities — SELECT * (all columns)'),
    'PROJ_TO_NAMED': ('selected * (all columns)',
                      'the question names specific attributes — select only those columns'),
    'PROJ_EDIT_COLS': ('selected the wrong set of columns',
                       're-derive exactly which attributes are asked; a refine follow-up keeps '
                       'the previous turn\'s projection'),
    'WHERE_DROP': ('added a WHERE condition the question never asked for',
                   'remove the extra condition — keep only constraints explicitly asked'),
    'WHERE_ADD': ('missed a condition stated in the question', 'add the missing constraint'),
    'WHERE_COL_SWAP': ('put the condition value on the wrong column',
                       'recheck which schema column the value belongs to'),
    'WHERE_VAL': ('used a wrong comparison value', 'recheck the value against the question'),
    'WHERE_REWRITE': ('wrote a wrong condition', 'recheck the condition against the question'),
    'TABLES_DROP': ('joined an unnecessary extra table',
                    'use fewer tables — only those the question needs'),
    'TABLES_ADD': ('missed a required table', 'add the table needed to answer the question'),
    'AGG_SWAP': ('chose the wrong aggregate',
                 'recheck what quantity is asked (count vs sum vs avg vs max/min, and over what)'),
}


def build_episode_index():
    """Train wrong turns -> (question, ops)."""
    rows = load_run(TRAIN_RUN)
    eps = []
    for t, _ in rows:
        ok = main_db_correct(t['pred_sql'], t['gold'], t['db_id'])
        if ok is None or ok:
            continue
        ops, _ = operators(t['pred_sql'], t['gold'])
        eps.append({'q': t['question'], 'ops': ops})
    return eps


def toks(s):
    return set(s.lower().replace('?', ' ').replace(',', ' ').split())


def retrieve(eps, cls, question, k=2):
    fams = FAMILY.get(cls, ())
    qt = toks(question)
    scored = []
    for e in eps:
        fam_ops = [o for o in e['ops'] if any(o.startswith(f) for f in fams)]
        if not fam_ops:
            continue
        j = len(qt & toks(e['q'])) / max(len(qt | toks(e['q'])), 1)
        scored.append((j, e, fam_ops[0]))
    scored.sort(key=lambda x: -x[0])
    return scored[:k]


def render(episodes):
    if not episodes:
        return ''
    lines = ['Known repairs of this system\'s own past mistakes on similar questions '
             '(from training logs, other databases):']
    for i, (_, e, op) in enumerate(episodes, 1):
        base = op.split('(')[0]
        mis, fix = MIS.get(base, ('made an interpretation mistake', 'recheck the question'))
        lines.append(f'{i}. Q: "{e["q"]}" — mistake: {mis}; repair: {fix}.')
    lines.append('Apply a similar repair ONLY IF the same misreading applies to the current '
                 'question; otherwise answer as you normally would.')
    return '\n'.join(lines)


def main():
    print('building train episode index...')
    eps = build_episode_index()
    print(f'  {len(eps)} repair episodes')
    print('fitting trigger + typing...')
    fkeys, (mu, sd, w, b), typing = fit_models()

    dev_rows = load_run(DEV_RUN)
    X = np.array([[features(t, p)[k] for k in fkeys] for t, p in dev_rows])
    scores = ((X - mu) / sd) @ w + b
    k = int(0.2 * len(dev_rows))
    thresh = np.sort(scores)[-k]
    fired_idx = [i for i in range(len(dev_rows)) if scores[i] >= thresh][:k]
    print(f'fired {len(fired_idx)} (identical protocol to e025)')

    def predict_class(f):
        best, bp = None, -1e9
        x = np.array([f[kk] for kk in fkeys])
        for c, (mu2, sd2, w2, b2) in typing.items():
            pr = float(((x - mu2) / sd2) @ w2 + b2)
            if pr > bp:
                best, bp = c, pr
        return best

    from mtsql.config import RunConfig
    from mtsql.gen.prompt import make_prompter
    from mtsql.llm.client import LLMClient
    from mtsql.gen.parser import structured_postprocess
    from mtsql.schema.value_index import build_value_map, snap_literals
    from mtsql.common import db_path as db_path_fn
    cfg = RunConfig.from_yaml('src/configs/e017_think_qwen.yaml')
    cfg.run_name = 'e026c_tmp'
    os.makedirs(cfg.run_dir, exist_ok=True)
    prompter = make_prompter(cfg)
    llm = LLMClient(cfg.model, cfg.base_url, cfg.api_key, think=True)

    hist = defaultdict(dict)
    for t, _ in dev_rows:
        hist[t['dialog_id']][t['turn_id']] = t

    jobs = []
    for i in fired_idx:
        t, p = dev_rows[i]
        cls = predict_class(features(t, p))
        guide = render(retrieve(eps, cls, t['question']))
        jobs.append((t, guide, cls))

    def regen(job):
        t, guide, cls = job
        try:
            inter = []
            for j in range(t['turn_id']):
                pt = hist[t['dialog_id']][j]
                inter.append({'utterance': pt['question'], 'query': pt['response']})
            inter.append({'utterance': t['question']})
            msgs = prompter.build(t['db_id'], inter)
            if guide:
                msgs[-1]['content'] += '\n\n' + guide
            resp = llm.chat(msgs, max_tokens=cfg.max_tokens)
            vdb = db_path_fn(cfg.dataset, t['db_id'], testsuite=True)
            sql = structured_postprocess(resp, vdb)
            return snap_literals(sql, build_value_map(db_path_fn(cfg.dataset, t['db_id'])))
        except Exception as e:
            print(f'  regen failed {t["dialog_id"]}-{t["turn_id"]}: {str(e)[:70]}')
            return ''

    from concurrent.futures import ThreadPoolExecutor
    print(f'regenerating {len(jobs)} turns with retrieved repair demos...')
    with ThreadPoolExecutor(max_workers=16) as pool:
        regens = list(pool.map(regen, jobs))

    results = []
    for (t, guide, cls), new_sql in zip(jobs, regens):
        orig_ok = ex_correct(t['pred_sql'], t['gold'], t['db_id'])
        new_ok = ex_correct(new_sql, t['gold'], t['db_id']) if new_sql else False
        ex = executor.run(new_sql, t['db_id']) if new_sql else None
        results.append({'dialog_id': t['dialog_id'], 'turn_id': t['turn_id'], 'db': t['db_id'],
                        'q': t['question'], 'cls': cls, 'guide': guide,
                        'orig_sql': t['pred_sql'], 'new_sql': new_sql,
                        'orig_ok': bool(orig_ok), 'new_ok': bool(new_ok),
                        'new_exec_ok': bool(ex and ex.status == 'ok' and ex.n_rows > 0),
                        'changed': bool(new_sql) and ' '.join(new_sql.lower().split()) !=
                                   ' '.join(t['pred_sql'].lower().split())})
    with open(OUT, 'w', encoding='utf-8') as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')

    n = len(results)
    fw = sum(not r['orig_ok'] for r in results)
    print(f'\nfired {n}: orig wrong {fw} ({100*fw/n:.0f}%)')
    def policy(name, accept):
        fx = br = 0
        for r in results:
            take = accept(r) and r['changed']
            ok = r['new_ok'] if take else r['orig_ok']
            fx += (ok and not r['orig_ok']); br += (r['orig_ok'] and not ok)
        print(f'  {name:34s} FIXED {fx:3d}  BROKEN {br:3d}  NET {fx-br:+d} '
              f'({100*(fx-br)/1203:+.2f}pp)')
        return fx - br
    print('=== PRE-REGISTERED policy (same as e025) ===')
    net = policy('P* accept iff regen exec-ok&nonempty', lambda r: r['new_exec_ok'])
    print('=== diagnostics ===')
    policy('always accept', lambda r: True)
    orc = sum(max(r['orig_ok'], r['new_ok']) for r in results) - sum(r['orig_ok'] for r in results)
    print(f'  {"pair-oracle (upper bound)":34s} +{orc} turns at perfect acceptance  [e025: +9]')
    per_cls = defaultdict(lambda: [0, 0, 0])
    for r in results:
        c = per_cls[r['cls'] or 'generic']
        c[0] += 1
        take = r['new_exec_ok'] and r['changed']
        ok = r['new_ok'] if take else r['orig_ok']
        c[1] += (ok and not r['orig_ok']); c[2] += (r['orig_ok'] and not ok)
    print('\nper predicted class (P*):   [e025: agg +3 | join 0 | pred_col -2 | proj -5]')
    for c, (nn, fx, br) in sorted(per_cls.items()):
        print(f'  {c:18s} fired {nn:3d}  fixed {fx:2d}  broken {br:2d}  net {fx-br:+d}')
    print(f'\nGATES: net>0 AND >e025(-4): {"YES" if net > 0 else "NO"};  net>=+8 wire: '
          f'{"YES" if net >= 8 else "NO"}')


if __name__ == '__main__':
    main()
