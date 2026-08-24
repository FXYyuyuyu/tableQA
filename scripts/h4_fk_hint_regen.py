#!/usr/bin/env python3
"""H4: FK-masquerade HINT REGENERATION on the turns flagged by the h1 detector (gold-free flags).

For each flagged turn (pred SELECTs/GROUP-BYs a raw FK-like id column without joining its
referenced table, question doesn't ask for ids): ONE regeneration call carrying the deterministic
hint "T.c stores ids referencing R — join R and return its human-readable column". Scored on
single-db EX vs the original pred (same metric as the h1 counts: 23 flagged-fail / 40 flagged-pass).

GATE (RESEARCH_LEDGER H4): net fixed - broken >= +0.5pp of the full run (1195 turns ≈ 6 turns net);
else kill.

Usage: DEEPSEEK_API_KEY=sk-... python scripts/h4_fk_hint_regen.py
"""
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from t2sql import llm, schema as schema_mod
from eval.exec_eval import eval_exec_match

import importlib.util
def _load(name):
    spec = importlib.util.spec_from_file_location(
        name, os.path.join(os.path.dirname(os.path.abspath(__file__)), name + '.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
h1 = _load('h1_fk_trap')

RUN = 'deepseek-v4-pro__seed_42__eot_pf__content_3__db_4__shot_per_db_4__coe'
LOG = os.path.join('log', 'sparc', RUN)
DB_ROOT = os.path.join('data', 'sparc', 'database')
OUT = os.path.join(LOG, 'h4_fk_hint_results.json')


def ex_ok(pred, gold, db):
    try:
        return eval_exec_match(db=os.path.join(DB_ROOT, db, db + '.sqlite'), p_str=pred,
                               g_str=gold, plug_value=False, keep_distinct=False,
                               progress_bar_for_each_datapoint=False) == 1
    except Exception:
        return False


def parse_sql(resp):
    if not resp:
        return ''
    for line in reversed(resp.splitlines()):
        s = line.strip().strip('`').strip()
        if s.upper().startswith('SELECT'):
            return ' '.join(s.strip(';').split())
    i = resp.upper().rfind('SELECT')
    return ' '.join(resp[i:].strip(';').split()) if i >= 0 else ''


def main():
    key = os.environ.get('DEEPSEEK_API_KEY')
    if not key:
        sys.exit('set DEEPSEEK_API_KEY')
    detailed = json.load(open(os.path.join(LOG, 'detailed.json'), encoding='utf-8'))
    tables = {d['db_id']: d for d in json.load(open('data/sparc/tables.json', encoding='utf-8'))}
    SCH = schema_mod.load()

    fk_cache, flagged = {}, []
    for did, dlg in detailed.items():
        db = dlg['db_id']
        if db not in fk_cache:
            fk_cache[db] = h1.infer_fk_like(os.path.join(DB_ROOT, db, db + '.sqlite'), tables[db])
        hist = []
        for t in dlg['turns']:
            fired, info = h1.detect(t['pred'], t['utterance'], fk_cache[db])
            if fired:
                flagged.append({'db': db, 'q': t['utterance'], 'pred': t['pred'],
                                'gold': t['gold'], 'trap': info, 'hist': list(hist)})
            hist.append((t['utterance'], t['pred']))
    print(f'flagged turns: {len(flagged)}')

    jobs = []
    for f in flagged:
        tab, col, ref = f['trap']
        sch = SCH.get(f['db'], {})
        schema_txt = '\n'.join(f'{t}({", ".join(sorted(c))})' for t, c in sch.get('by_tab', {}).items())
        hist_txt = '\n'.join(f'Q: {q}\nSQL: {s}' for q, s in f['hist'][-2:]) or '(first turn)'
        prompt = [{'role': 'user', 'content': f'''A SQL query for a multi-turn text-to-SQL task may expose a raw foreign-key id instead of the human-readable value.

Database schema:
{schema_txt}

Dialogue so far:
{hist_txt}

Current question: {f['q']}

Current SQL:
{f['pred']}

Hint: column {tab}.{col} stores ids referencing table {ref}. The question does not ask for ids, so if this column is returned or grouped as an answer value, JOIN {ref} and use its human-readable column (e.g. a name) instead of the raw id. If the current SQL is already appropriate, keep it unchanged.

Reply with the final SQL alone on the last line, starting with SELECT.'''}]
        jobs.append((f, prompt))

    from concurrent.futures import ThreadPoolExecutor
    def call(job):
        try:
            return llm.sample(job[1], 'deepseek-v4-pro', key, 'https://api.deepseek.com',
                              n=1, temperature=0.0, max_tokens=3000)[0]
        except Exception as e:
            print(f'  call failed: {str(e)[:80]}')
            return ''
    with ThreadPoolExecutor(max_workers=8) as pool:
        replies = list(pool.map(call, jobs))

    results, fixed, broken, kept_wrong, kept_right = [], [], [], 0, 0
    n_turns_total = sum(len(d['turns']) for d in detailed.values())
    for (f, _), r in zip(jobs, replies):
        new_sql = parse_sql(r) or f['pred']
        old_ok = ex_ok(f['pred'], f['gold'], f['db'])
        new_ok = ex_ok(new_sql, f['gold'], f['db'])
        if not old_ok and new_ok: fixed.append(f)
        elif old_ok and not new_ok: broken.append((f, new_sql))
        elif old_ok: kept_right += 1
        else: kept_wrong += 1
        results.append({'db': f['db'], 'q': f['q'], 'trap': f['trap'], 'old': f['pred'],
                        'new': new_sql, 'old_ok': old_ok, 'new_ok': new_ok})
    net = len(fixed) - len(broken)
    print(f'\nH4 hint-regeneration on {len(flagged)} flagged turns:')
    print(f'  fixed {len(fixed)}  broken {len(broken)}  kept-right {kept_right}  kept-wrong {kept_wrong}')
    print(f'  net {net:+d} turns = {100*net/n_turns_total:+.2f}pp of the full run ({n_turns_total} turns)')
    print(f'  GATE net >= +0.5pp (~+6 turns): {"PASS" if net >= 6 else "FAIL"}')
    for f, new_sql in broken[:5]:
        print(f'  BROKE: {f["q"][:60]}\n    old: {f["pred"][:90]}\n    new: {new_sql[:90]}')
    json.dump(results, open(OUT, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(f'saved -> {OUT}')


if __name__ == '__main__':
    main()
