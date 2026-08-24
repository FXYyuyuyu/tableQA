#!/usr/bin/env python3
"""e048 LLM-REASONING candidate SELECTION (the untested selection lever; exploits the 8B's reasoning
where the gap actually is). e040 proved: oracle 81-83% but deterministic consensus caps ~68 = the
14.79pp gap is SELECTION. Trained selectors ANTI-transfer (e031: train switch-rate 0.84 vs dev 0.42),
hand-rules net ~0. UNTESTED = let the FROZEN 8B REASON over the candidates + their execution results
and pick — no training (no anti-transfer), semantic judgment (what the memory says is needed).

Acts ONLY on disagreement turns (>1 distinct nonempty result group among the 8 repaired candidates);
on agreement turns it equals consensus. Pool = 6 configs + NL-only + result-grounded (oracle 82.79).
Baselines: P4+nl7 consensus (68.00) and P4+nl7+RG consensus.

Usage: PYTHONPATH=src:. python src/experiments/e048_llmselect/select_test.py [--n 1203]
"""
import argparse
import json
import os
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), 'src'))
sys.path.insert(0, os.path.join(os.getcwd(), 'src', 'experiments', 'e043_cascade'))
from t2sql.genutil import ex_correct
from t2sql import executor
from compose_m2_p4 import CONFIGS, load, repair, consensus, align_nlonly
from mtsql.gen.structured import StructuredPrompter
from mtsql.llm.client import LLMClient
from types import SimpleNamespace

SEL_SYSTEM = """You are picking the ONE correct SQL query for the CURRENT question in a multi-turn
conversation. You are given the schema, the dialogue history, the current question, and several CANDIDATE
queries each with the ACTUAL ROWS it returns. The candidates all execute, so judge by MEANING, not syntax:
- Does the candidate select exactly what the question asks (right columns; whole-entity -> all columns;
  "how many" -> a count)?
- Does it apply the right filters/joins, and correctly carry over or drop conditions from the history?
- Does its RESULT look like a plausible answer to THIS question (right shape, not obviously too many/few)?
Reason briefly, then output `CHOICE: k` (the number of the best candidate)."""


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
    ap = argparse.ArgumentParser(); ap.add_argument('--n', type=int, default=1203); a = ap.parse_args()
    runs = {c: load(c) for c in CONFIGS}
    nl = align_nlonly()
    rg_raw = json.load(open('/tmp/_e047/outs.json'))
    rg = {}
    for kk, v in rg_raw.items():
        d, ti = kk.split('|'); rg[(str(d), int(ti))] = v
    e017 = runs['e017_think_qwen']
    by = defaultdict(dict)
    for (d, ti), t in e017.items():
        by[d][ti] = t
    keys = sorted(runs[CONFIGS[0]], key=lambda k: (int(k[0]), k[1]))[:a.n]

    cfg = SimpleNamespace(dataset='sparc', model='Qwen3-8B', api_key='DUMMY_KEY',
                          base_url='http://localhost:8017/v1', run_dir='/tmp/_e048',
                          prompt_mode='structured', history_mode='response', structured_demos=True,
                          component_edit=False, rolestate=False, multiplicity_rule=False,
                          schema_mode='ddl', transition_k=0, proj_conv=False)
    os.makedirs('/tmp/_e048', exist_ok=True)
    pm = StructuredPrompter(cfg)
    llm = LLMClient('Qwen3-8B', 'http://localhost:8017/v1', 'DUMMY_KEY', think=True)
    schema_of = {}

    def run_turn(k):
        d, ti = k
        t = e017[k]; db, gold = t['db_id'], t['gold']
        # repaired candidate pool
        pool = [repair(runs[c][k]['pred_sql'], db) for c in CONFIGS if k in runs[c]]
        if k in nl:
            pool.append(repair(nl[k], db))
        if k in rg:
            pool.append(repair(rg[k], db))
        cons = consensus(pool, db)                     # deterministic baseline pick
        # dedupe to DISTINCT nonempty result groups
        groups = {}
        for s in pool:
            g = sig(s, db)
            if g is not None and g not in groups:
                groups[g] = s
        distinct = list(groups.values())
        if len(distinct) <= 1:                          # agreement -> consensus == only group
            return k, cons, cons
        # LLM-reasoning selection over distinct candidates
        if db not in schema_of:
            schema_of[db] = pm._pm.get_db_prompt(pm._args, db)
        hist = []
        for j in range(ti):
            if j in by[d]:
                hist.append(f"Q: {by[d][j]['question']}\nSQL: {' '.join((by[d][j]['pred_sql'] or '').split())}")
        hb = ('Dialogue history:\n' + '\n'.join(hist) + '\n\n') if hist else ''
        clines = []
        for i, s in enumerate(distinct):
            clines.append(f"[{i}] {' '.join((s or '').split())}\n    -> {result_str(s, db)}")
        user = (f"Database schema:\n{schema_of[db]}\n\n{hb}CURRENT question: {t['question']}\n\n"
                f"CANDIDATES:\n" + '\n'.join(clines) + "\n\nReason, then `CHOICE: k`.")
        try:
            resp = llm.chat([{'role': 'system', 'content': SEL_SYSTEM}, {'role': 'user', 'content': user}],
                            max_tokens=2000)
            import re
            m = re.findall(r'CHOICE:\s*(\d+)', resp)
            idx = int(m[-1]) if m else None
            pick = distinct[idx] if (idx is not None and 0 <= idx < len(distinct)) else cons
        except Exception:
            pick = cons
        return k, pick, cons

    picks = {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        done = 0
        for k, pick, cons in ex.map(run_turn, keys):
            picks[k] = (pick, cons); done += 1
            if done % 200 == 0:
                print(f'  {done}/{len(keys)}', flush=True)

    sel_ok = cons_ok = n = changed = win = loss = 0
    for k in keys:
        t = e017[k]; db, gold = t['db_id'], t['gold']
        pick, cons = picks[k]; n += 1
        so = ex_correct(pick, gold, db); co = ex_correct(cons, gold, db)
        sel_ok += so; cons_ok += co
        if pick != cons:
            changed += 1
            win += (so and not co); loss += (co and not so)
    print(f'\n=== {n} turns ===')
    print(f'  consensus (P4+nl7+RG) : {100*cons_ok/n:.2f}')
    print(f'  LLM-reasoning select  : {100*sel_ok/n:.2f}   (Δ {100*(sel_ok-cons_ok)/n:+.2f})')
    print(f'  changed {changed} turns: won {win}, lost {loss} (net {win-loss:+d})')
    json.dump({f'{k[0]}|{k[1]}': picks[k][0] for k in keys}, open('/tmp/_e048/picks.json', 'w'))


if __name__ == '__main__':
    main()
