#!/usr/bin/env python3
"""[NEW] Elicit EXPLICIT reasoning to find the ROOT CAUSE of errors (not just SQL-surface diff).

The CoE trace is silent on first-turn schema-linking errors (25% of error turns are "can be written
directly -> SELECT ...", zero rationale). So we cannot tell WHY the model chose a wrong table/column.
This forces a structured CoT -- INTENT -> LINKING(with reason) -> PROJECTION -> SQL -- on the error
turns, then (a) scores the new SQL on test-suite EX (does deliberation FIX it?) and (b) dumps the
reasoning so each error's cause can be labelled: misunderstand / convention-gap / ambiguity / prompt.

Usage:
  DEEPSEEK_API_KEY=sk-... python scripts/test_explicit_cot.py --n 30 [--only_silent]
"""
import argparse, json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from t2sql import schema as schema_mod, dbcontent, llm, genutil
from scripts.test_indep_linking import schema_str

D = 'log/sparc/deepseek-v4-pro__seed_42__eot_pf__content_3__db_4__shot_per_db_4__coe'

PROMPT = """{schema}

Conversation so far:
{hist}
CURRENT question: {q}

Think in EXACTLY these steps, then give the SQL:
1. INTENT: what exactly is the question asking for? Name the answer's entity and the attribute(s) wanted. If it wants to IDENTIFY entities (not one attribute), say so.
2. LINKING: which table(s) and column(s) hold that answer? For each, state WHY (cite the column name or example values that match the question words).
3. PROJECTION: exactly which columns go in SELECT (the whole row, or specific ones)? Justify.
4. SQL: the final SQLite query on one line, prefixed 'SQL:'.
"""


def error_turns(only_silent):
    txt = open(D + '/dev_ts.txt', encoding='utf-8').read()
    fails = re.findall(r'EX fail\nid: (\d+)-(\d+)\n\w+ pred: (.*?)\n\w+ gold: (.*?)\n', txt)
    det = json.load(open(D + '/detailed.json'))
    out = []
    for i, j, pred, gold in fails:
        i, j = int(i), int(j)
        dlg = det.get(str(i))
        if dlg is None or j >= len(dlg['turns']):
            continue
        t = dlg['turns'][j]
        r = (t.get('coe_response') or '').lower()
        silent = 'can be written directly' in r or len(r) < 120
        if only_silent and not silent:
            continue
        out.append({'id': f'{i}-{j}', 'db': dlg['db_id'], 'q': t['utterance'],
                    'hist': [h['utterance'] for h in t.get('history', [])],
                    'pred': pred, 'gold': gold, 'silent': silent})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=30)
    ap.add_argument('--only_silent', action='store_true', help='only the zero-rationale error turns')
    ap.add_argument('--model', default='deepseek-v4-pro')
    ap.add_argument('--api_key', default=os.environ.get('DEEPSEEK_API_KEY', ''))
    ap.add_argument('--base_url', default='https://api.deepseek.com')
    a = ap.parse_args()
    if not a.api_key:
        sys.exit('set DEEPSEEK_API_KEY or pass --api_key')
    SCH = schema_mod.load()
    turns = error_turns(a.only_silent)[:a.n]
    print(f'testing {len(turns)} error turns (only_silent={a.only_silent})\n')
    fixed = 0
    dump = []
    for t in turns:
        sch = SCH[t['db']]
        msg = [{'role': 'user', 'content': PROMPT.format(
            schema=schema_str(t['db'], sch),
            hist='\n'.join(f'  - {h}' for h in t['hist']) or '  (none)', q=t['q'])}]
        out = llm.sample(msg, a.model, a.api_key, a.base_url, n=1, temperature=0.0, max_tokens=1600)[0]
        m = re.search(r'SQL:\s*(.+)', out, re.S)
        raw = m.group(1).strip() if m else out
        # robust: take the last SELECT... statement, strip stray backticks/semicolons
        sels = re.findall(r'(?is)\bselect\b.+?(?:;|`|$)', raw)
        cand = (sels[-1] if sels else raw).strip().strip('`').rstrip(';').strip()
        sql = genutil.postprocess(cand)
        ok = genutil.ex_correct(sql, t['gold'], t['db'])
        fixed += ok
        print(f"[{t['id']}] {'FIXED' if ok else 'still-wrong'}  Q: {t['q']}")
        print(f"    gold: {t['gold'][:80]}")
        print(f"    CoT-sql: {sql[:80]}")
        dump.append({**t, 'cot': out, 'cot_sql': sql, 'fixed': bool(ok)})
    out_path = os.path.join('scripts', 'cot_dump.json')
    json.dump(dump, open(out_path, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
    print(f"\n=== explicit-CoT on {len(turns)} error turns: FIXED {fixed}/{len(turns)} "
          f"({100*fixed/len(turns):.0f}%) ===")
    print(f"full reasoning dumped to {out_path} -> read it to label each cause "
          "(misunderstand / convention-gap / ambiguity / prompt)")


if __name__ == '__main__':
    main()
