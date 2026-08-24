#!/usr/bin/env python3
"""e050 CURRENT-TURN-INFORMED PRIOR RE-SELECTION (core test of the backward-cascade-repair mechanism).
Diagnosis: the cascade is catastrophic on the 23% polluted-history turns (pred-H 37 vs gold-H 70); 40%
of the 100 cascade-victim turns have their wrong prior's CORRECT version in the 8-candidate pool (ceiling
3.33pp). The novel claim: the CURRENT turn's question presupposes what the prior returned, so it can
disambiguate the prior's correct interpretation that greedy commit (which lacked the current turn) could
not. This test measures ONLY that: given turn N-1's DISTINCT candidate results + turn N's question, can
the frozen 8B pick the prior consistent with the current question? Accuracy vs the gold prior.

If pick-accuracy >> the base rate (consensus already gets), the full repair mechanism is realizable.
Zero turn-N regeneration — isolates the disambiguation signal.

Usage: PYTHONPATH=src:. python src/experiments/e050_cascade_repair/prior_reselect.py
"""
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), 'src'))
sys.path.insert(0, os.path.join(os.getcwd(), 'src', 'experiments', 'e043_cascade'))
from t2sql.genutil import ex_correct
from t2sql import executor
from compose_m2_p4 import CONFIGS, load, repair, align_nlonly
from mtsql.gen.structured import StructuredPrompter
from mtsql.llm.client import LLMClient
from types import SimpleNamespace

SEL_SYS = """A user is having a multi-turn conversation with a database. You are given the schema, the
PREVIOUS question, several candidate results for it, and the CURRENT follow-up question. The current
question PRESUPPOSES what the previous answer was (e.g. "of those, which are in Europe" presupposes the
previous answer was a set of countries/entities filterable by region; "how many of them" presupposes a
set to count). Use that presupposition to pick the candidate previous-result that the current question
is consistent with. Reason briefly, then output `CHOICE: k`."""


def result_str(sql, db, k=6):
    r = executor.run(sql or '', db)
    if r.status != 'ok':
        return '(error)'
    if r.n_rows == 0:
        return '(0 rows)'
    body = '; '.join('(' + ', '.join(str(x) for x in row) + ')' for row in r.rows[:k])
    return f'{r.n_rows} rows: ' + body + (f' ...(+{r.n_rows-k})' if r.n_rows > k else '')


def sig(sql, db):
    r = executor.run(sql or '', db)
    return (tuple(sorted(r.rows)), len(r.columns)) if (r.status == 'ok' and r.n_rows > 0) else None


def main():
    runs = {c: load(c) for c in CONFIGS}
    nl = align_nlonly()
    e017 = runs['e017_think_qwen']
    gold = load('e017_goldH_eval')
    keys = sorted(runs[CONFIGS[0]], key=lambda k: (int(k[0]), k[1]))

    def okp(k):
        return bool(ex_correct(e017[k]['pred_sql'], e017[k]['gold'], e017[k]['db_id']))

    def okg(k):
        return k in gold and bool(ex_correct(gold[k]['pred_sql'], gold[k]['gold'], gold[k]['db_id']))

    # cascade victims whose immediately-prior turn is wrong AND recoverable from candidates
    targets = []
    for k in keys:
        d, ti = k
        if ti == 0:
            continue
        polluted = any(not okp((d, j)) for j in range(ti) if (d, j) in e017)
        if not (polluted and not okp(k) and okg(k)):
            continue
        pk = (d, ti - 1)
        if pk not in e017 or okp(pk):
            continue                        # immediate prior must be the wrong one
        targets.append(k)
    print(f'targets (victim, immediate prior wrong): {len(targets)}', flush=True)

    cfg = SimpleNamespace(dataset='sparc', model='Qwen3-8B', api_key='DUMMY_KEY',
                          base_url='http://localhost:8017/v1', run_dir='/tmp/_e050',
                          prompt_mode='structured', history_mode='response', structured_demos=True,
                          component_edit=False, rolestate=False, multiplicity_rule=False,
                          schema_mode='ddl', transition_k=0, proj_conv=False)
    os.makedirs('/tmp/_e050', exist_ok=True)
    pm = StructuredPrompter(cfg)
    llm = LLMClient('Qwen3-8B', 'http://localhost:8017/v1', 'DUMMY_KEY', think=True)
    schema_of = {}

    def run_turn(k):
        d, ti = k
        pk = (d, ti - 1)
        db = e017[k]['db_id']
        prior_gold = gold[pk]['gold'] if pk in gold else e017[pk]['gold']
        # DISTINCT candidate results for the prior turn
        pool = [repair(runs[c][pk]['pred_sql'], db) for c in CONFIGS if pk in runs[c]]
        if pk in nl:
            pool.append(repair(nl[pk], db))
        seen, distinct = {}, []
        for s in pool:
            g = sig(s, db)
            if g is not None and g not in seen:
                seen[g] = s; distinct.append(s)
        if len(distinct) <= 1:
            return k, None, None       # nothing to disambiguate
        # does the pool CONTAIN the correct prior?
        correct_idx = next((i for i, s in enumerate(distinct) if ex_correct(s, prior_gold, db)), None)
        if db not in schema_of:
            schema_of[db] = pm._pm.get_db_prompt(pm._args, db)
        clines = [f"[{i}] {result_str(s, db)}" for i, s in enumerate(distinct)]
        user = (f"Database schema:\n{schema_of[db]}\n\nPREVIOUS question: {e017[pk]['question']}\n"
                f"Candidate previous-results:\n" + '\n'.join(clines) +
                f"\n\nCURRENT follow-up question: {e017[k]['question']}\n\nWhich candidate is the previous "
                f"answer consistent with the current question? `CHOICE: k`.")
        try:
            resp = llm.chat([{'role': 'system', 'content': SEL_SYS}, {'role': 'user', 'content': user}],
                            max_tokens=1500)
            import re
            m = re.findall(r'CHOICE:\s*(\d+)', resp)
            pick = int(m[-1]) if m else None
        except Exception:
            pick = None
        return k, pick, correct_idx

    n = have = picked_right = consensus_would = 0
    with ThreadPoolExecutor(max_workers=8) as ex:
        for k, pick, correct_idx in ex.map(run_turn, targets):
            if correct_idx is None and pick is None:
                continue
            n += 1
            if correct_idx is not None:
                have += 1
                if pick == correct_idx:
                    picked_right += 1
    print(f'\n=== prior re-selection on {n} multi-candidate victim turns ===')
    print(f'  pool contains correct prior : {have}/{n} = {100*have/max(n,1):.0f}%')
    print(f'  model PICKED the correct prior: {picked_right}/{have} = {100*picked_right/max(have,1):.0f}%  '
          f'(realizable recovery of the 3.33pp ceiling)')


if __name__ == '__main__':
    main()
