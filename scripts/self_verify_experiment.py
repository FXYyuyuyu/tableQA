#!/usr/bin/env python3
"""
[NEW] Self-verification experiment for multi-turn Text-to-SQL.

Research question
-----------------
In the NO-GOLD setting, given only (schema + dialogue history + current question +
candidate SQL), can the LLM:
  (A) DETECT that its own SQL is wrong, classifying it into 5 error types; and
  (B) CORRECT it -- regenerate a SQL that actually passes the test-suite EX?

Why a 2x2 design (not just "feed the error samples")
----------------------------------------------------
A self-checker that flags everything as wrong would get 100% recall but be useless,
because it would also destroy already-correct SQL.  So we run TWO groups and read the
result as a confusion matrix:

  ERROR group   (EX-fail turns): measures detection RECALL + real FIX rate.
  CONTROL group (EX-pass turns): measures FALSE-FLAG rate + DAMAGE (breaks correct SQL).

Headline = projected full-dev EX delta, weighting each group by its base rate
(316 EX-fail / 879 EX-pass on this run):
    net = repaired_on_errors - broken_on_controls .

EX judgement uses the SAME settings as the official metric:
    eval_exec_match(plug_value=False, keep_distinct=False) on database-testsuite.

Usage
-----
    export DEEPSEEK_API_KEY=...
    export https_proxy=socks5://127.0.0.1:7897        # if needed
    python scripts/self_verify_experiment.py --n 150 [--resume]
    python scripts/self_verify_experiment.py --n 30   # quick smoke test
"""

import argparse
import json
import os
import random
import re
import sys
from collections import Counter
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from eval.exec_eval import eval_exec_match
from util.gpt import get_response
from util.prompt import PromptMaker

# ----------------------------------------------------------------- defaults
LOG_DIR = 'log/sparc/deepseek-v4-pro__seed_42__eot_pf__content_3__db_4__shot_per_db_4__coe'
DATASET = 'sparc'
TESTSUITE_DIR = os.path.join('data', DATASET, 'database-testsuite')

# The 5 error types the LLM is asked to look for, with rich descriptions so the
# self-check has a concrete checklist rather than a vague "is this right?".
ERROR_TYPES_DESC = """\
1. schema_link  (Schema Link Error / 模式链接错误)
   - references a table or column name that does not exist in the schema;
   - attaches a column to the wrong table (e.g. a.col where col belongs to b);
   - picks a wrong-but-existing column for the asked concept
     (e.g. selecting an id column when the question asks for a name; using
      `country` where `nationality` was meant).

2. predicate  (Predicate Error / WHERE-HAVING 条件错误)
   - a filter required by the question is missing, or an extra filter is added;
   - wrong comparison operator or direction (> vs <, = vs !=);
   - wrong literal value: misspelling, wrong case, or a value not present in the
     column (e.g. 'France' vs 'FR', 'Jetblue' vs 'JetBlue');
   - should use LIKE / range but uses strict equality (or vice-versa);
   - aggregation filter put in WHERE instead of HAVING.

3. join  (JOIN Error / 关联关系错误)
   - a needed table join is missing;
   - the ON condition pairs columns that are NOT a foreign-key relation;
   - joins the wrong table;
   - joins an extra table that is never used, changing row counts / aggregates.

4. context  (Multi-turn Context Error / 多轮上下文错误)
   - drops a filter / entity established in an earlier turn that THIS turn should
     still carry forward;
   - keeps an old condition that this turn was supposed to override or cancel;
   - resolves a pronoun / ellipsis ("those", "them", "of these") to the wrong
     entity from the dialogue history.

5. set_operation  (Set Operation Error / 集合操作错误)
   - the question implies INTERSECT / UNION / EXCEPT / NOT IN ("both ... and",
     "either", "but not", "that do not") but the SQL omits it or uses the wrong
     operator, or the two sides of the set operation are swapped."""

SYSTEM_PROMPT = (
    "You are a meticulous SQL reviewer for a multi-turn Text-to-SQL system. "
    "You are given a database schema, the dialogue history, the current question, "
    "and a CANDIDATE SQL produced by another model. You do NOT have the gold answer. "
    "Judge ONLY from the schema and the questions whether the candidate SQL correctly "
    "answers the current question. Be precise: do not invent problems. If the SQL "
    "already answers the question correctly, say so and return it unchanged."
)

USER_TEMPLATE = """\
Database schema:
{schema}

Dialogue history (previous turns in this conversation, with the SQL that was accepted):
{history}

Current question (turn {turn_no}): {question}

Candidate SQL to review:
{candidate}

Check the candidate SQL ONLY for these error types:
{error_types}

Decide:
- If the candidate SQL correctly answers the current question given the schema and
  history, set "has_error" to false and return the SQL unchanged in "corrected_sql".
- If (and only if) it has one or more of the above errors, set "has_error" to true,
  list the matching type names in "error_types", briefly explain in "explanation",
  and put the FIXED SQL in "corrected_sql".

Respond with ONLY a JSON object, no markdown fences, in exactly this form:
{{"has_error": <true|false>, "error_types": [<subset of the 5 names>], "explanation": "<short>", "corrected_sql": "<a single SQL statement>"}}"""

VALID_TYPES = {'schema_link', 'predicate', 'join', 'context', 'set_operation'}


# ----------------------------------------------------------------- data prep
def build_args(model, api_key, base_url):
    """Minimal args namespace reused by PromptMaker (schema) and get_response (LLM)."""
    return SimpleNamespace(
        dataset=DATASET, api_doc=False, pf='eot', content=3, dca=False,
        gpt=model, api_key=api_key, base_url=base_url,
    )


def load_pool(log_dir):
    """Return one record per dev turn with predicted history and an EX-fail flag.

    Records come from detailed.json (has every turn's pred + gold); the EX-fail set
    comes from errors.json so the label matches the official test-suite metric.
    History SQL uses the model's OWN previous predictions (realistic context, no gold leak).
    """
    with open(os.path.join(log_dir, 'detailed.json'), encoding='utf-8') as f:
        detailed = json.load(f)
    with open(os.path.join(log_dir, 'errors.json'), encoding='utf-8') as f:
        errors = json.load(f)
    ex_fail = {(e['dialog_id'], e['turn_id']) for e in errors if e.get('ex_fail')}

    pool = []
    for did_str, dialog in detailed.items():
        did = int(did_str)
        turns = dialog['turns']
        for j, t in enumerate(turns):
            hist = [{'utterance': turns[k]['utterance'], 'sql': turns[k]['pred']}
                    for k in range(j)]
            pool.append({
                'dialog_id': did, 'turn_id': t['turn_id'], 'db_id': dialog['db_id'],
                'utterance': t['utterance'], 'gold': t['gold'], 'pred': t['pred'],
                'history': hist, 'is_ex_fail': (did, t['turn_id']) in ex_fail,
            })
    return pool


def sample_groups(pool, n, seed):
    """Balanced sample: n EX-fail (error group) + n EX-pass (control group)."""
    rng = random.Random(seed)
    err = [r for r in pool if r['is_ex_fail']]
    ok = [r for r in pool if not r['is_ex_fail']]
    rng.shuffle(err)
    rng.shuffle(ok)
    return err[:n], ok[:n]


def format_history(history):
    if not history:
        return '  (none - this is the first turn of the dialogue)'
    return '\n'.join(f'  Turn {i + 1}: "{h["utterance"]}"  ->  {h["sql"]}'
                     for i, h in enumerate(history))


# ----------------------------------------------------------------- preflight
def preflight(args):
    """Fail FAST with a clear message if the key/base_url/model is wrong.

    get_response() retries forever on errors, which (with buffered stdout) looks like
    a silent hang -- exactly the placeholder-key trap. This makes one tiny direct call
    and aborts loudly instead.
    """
    import openai
    if not args.api_key or args.api_key.startswith('<'):
        sys.exit(f"[preflight] FATAL: api_key looks like a placeholder ('{args.api_key}'). "
                 f"Pass your REAL key, not <...>.")
    try:
        client = openai.OpenAI(api_key=args.api_key, base_url=args.base_url)
        client.chat.completions.create(
            model=args.gpt, messages=[{'role': 'user', 'content': 'ping'}], max_tokens=1)
    except Exception as e:
        sys.exit(f"[preflight] FATAL: API check failed for model={args.gpt} "
                 f"base_url={args.base_url}\n  {type(e).__name__}: {e}")
    print(f'[preflight] OK: {args.gpt} @ {args.base_url} reachable.')


# ----------------------------------------------------------------- LLM self-check
def parse_json_reply(text):
    """Extract the JSON verdict from the model reply, tolerating ```json fences."""
    if text is None:
        return None
    s = text.strip()
    if s.startswith('```'):
        s = re.sub(r'^```[a-zA-Z]*\n?', '', s).rstrip('`').strip()
    try:
        return json.loads(s)
    except Exception:
        m = re.search(r'\{.*\}', s, re.DOTALL)        # last resort: first {...} block
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                return None
        return None


def self_check(prompt_maker, args, record):
    """One self-verification call. Returns (has_error, types, corrected_sql, raw)."""
    schema = prompt_maker.get_db_prompt(args, record['db_id'])
    user = USER_TEMPLATE.format(
        schema=schema,
        history=format_history(record['history']),
        turn_no=record['turn_id'] + 1,
        question=record['utterance'],
        candidate=record['pred'],
        error_types=ERROR_TYPES_DESC,
    )
    # [exec_feedback] inject execution evidence (after the SQL, before the checklist) so the
    # judge can see WHAT the SQL actually returns
    if getattr(args, 'exec_feedback', False):
        fb = format_exec_feedback(execute_preview(record['pred'], record['db_id']))
        user = user.replace('Check the candidate SQL ONLY for these error types:',
                            fb + '\n\nCheck the candidate SQL ONLY for these error types:')
    messages = [{'role': 'system', 'content': SYSTEM_PROMPT},
                {'role': 'user', 'content': user}]
    raw = get_response(messages, args, max_tokens=1200)
    verdict = parse_json_reply(raw)
    if verdict is None:
        return False, [], record['pred'], raw          # parse failure = treat as "no flag"
    has_error = bool(verdict.get('has_error', False))
    # `or []` guards against the model emitting "error_types": null (None is not iterable)
    types = [t for t in (verdict.get('error_types') or []) if t in VALID_TYPES]
    corrected = verdict.get('corrected_sql') or record['pred']
    corrected = ' '.join(str(corrected).strip().strip(';').split())
    return has_error, types, corrected, raw


# ----------------------------------------------------------------- EX judge
def ex_correct(sql, gold, db_id):
    """Official EX: test-suite, plug_value=False, keep_distinct=False. 1 if correct."""
    db = os.path.join(TESTSUITE_DIR, db_id, db_id + '.sqlite')
    try:
        return eval_exec_match(db=db, p_str=sql, g_str=gold, plug_value=False,
                               keep_distinct=False, progress_bar_for_each_datapoint=False) == 1
    except Exception:
        return False


# ----------------------------------------------------------------- execution feedback
import sqlite3

DB_DIR = os.path.join('data', DATASET, 'database')   # main DB (the one the question is about)


def execute_preview(sql, db_id, sample=5, cap=2000):
    """Run the candidate on the MAIN db (not test-suite) to get evidence for the judge.

    Returns dict(status, error, columns, n_rows, sample_rows). This is the discriminative
    signal the question+schema alone lack: wrong column -> wrong kind of values returned,
    wrong value -> 0 rows, agg/group error -> wrong row count / column shape.
    """
    path = os.path.join(DB_DIR, db_id, db_id + '.sqlite')
    try:
        con = sqlite3.connect(path)
        con.text_factory = lambda b: b.decode(errors='ignore') if isinstance(b, bytes) else b
        cur = con.cursor()
        cur.execute(sql)
        cols = [d[0] for d in cur.description] if cur.description else []
        rows = cur.fetchmany(cap)
        con.close()
        return {'status': 'ok', 'error': '', 'columns': cols,
                'n_rows': len(rows), 'capped': len(rows) >= cap, 'sample_rows': rows[:sample]}
    except Exception as e:
        try:
            con.close()
        except Exception:
            pass
        return {'status': 'error', 'error': str(e), 'columns': [],
                'n_rows': 0, 'capped': False, 'sample_rows': []}


def format_exec_feedback(fb):
    if fb['status'] == 'error':
        return ("Execution result of the candidate SQL on the database:\n"
                f"  STATUS: ERROR -> {fb['error']}\n"
                "  (the SQL failed to execute; it is almost certainly wrong)")
    cnt = f"{fb['n_rows']}{'+ (truncated)' if fb['capped'] else ''}"
    lines = [f"    {tuple(r)}" for r in fb['sample_rows']] or ["    (no rows)"]
    return ("Execution result of the candidate SQL on the database:\n"
            f"  STATUS: OK\n"
            f"  returned columns: {fb['columns']}\n"
            f"  row count: {cnt}\n"
            f"  sample rows (up to 5):\n" + "\n".join(lines) + "\n"
            "  Judge whether these returned columns/values/row-count actually match what the "
            "question asks for (e.g. asked for names but got id codes, or got 0 rows because a "
            "filter value is wrong, or got 1 row when a per-group breakdown was expected).")


# ----------------------------------------------------------------- run one record
def run_record(prompt_maker, args, rec):
    """Self-check a record; if flagged, the rewrite IS the corrected SQL.

    Records the EX correctness of the original pred and of the post-review SQL so we
    can build the confusion matrix.  No-flag => post == original (unchanged).
    """
    orig_ex = ex_correct(rec['pred'], rec['gold'], rec['db_id'])
    has_error, types, corrected, raw = self_check(prompt_maker, args, rec)
    if has_error:
        final_sql = corrected
    else:
        final_sql = rec['pred']
    final_ex = ex_correct(final_sql, rec['gold'], rec['db_id']) if has_error else orig_ex
    return {
        'dialog_id': rec['dialog_id'], 'turn_id': rec['turn_id'], 'db_id': rec['db_id'],
        'is_ex_fail': rec['is_ex_fail'],
        'orig_ex_pass': orig_ex,
        'flagged': has_error, 'flagged_types': types,
        'final_sql': final_sql, 'final_ex_pass': final_ex,
        'utterance': rec['utterance'], 'gold': rec['gold'], 'pred': rec['pred'],
    }


# ----------------------------------------------------------------- reporting
def report(results):
    err = [r for r in results if r['is_ex_fail']]
    ok = [r for r in results if not r['is_ex_fail']]

    def pct(a, b):
        return f'{100 * a / b:.1f}%' if b else 'n/a'

    print('\n' + '=' * 70)
    print(f'ERROR GROUP  (truly EX-fail candidates, N={len(err)})')
    print('=' * 70)
    flagged = [r for r in err if r['flagged']]
    repaired = [r for r in err if r['flagged'] and r['final_ex_pass']]
    print(f'  detection recall (flagged as error):        {len(flagged):3d}/{len(err)}  {pct(len(flagged), len(err))}')
    print(f'  of flagged -> rewrite passes EX (real fix):  {len(repaired):3d}/{len(flagged)}  {pct(len(repaired), len(flagged))}')
    print(f'  NET repaired (EX-fail -> EX-pass):           +{len(repaired)} turns')
    tc = Counter(t for r in flagged for t in r['flagged_types'])
    print(f'  error types the LLM assigned: {dict(tc)}')

    print('\n' + '=' * 70)
    print(f'CONTROL GROUP  (already EX-pass candidates, N={len(ok)})')
    print('=' * 70)
    ok_real = [r for r in ok if r['orig_ex_pass']]               # sanity: should be ~all
    false_flag = [r for r in ok_real if r['flagged']]
    broken = [r for r in ok_real if r['flagged'] and not r['final_ex_pass']]
    print(f'  (sanity) controls confirmed EX-pass:         {len(ok_real)}/{len(ok)}')
    print(f'  false-flag rate (correct SQL flagged):       {len(false_flag):3d}/{len(ok_real)}  {pct(len(false_flag), len(ok_real))}')
    print(f'  of flagged -> rewrite now FAILS (damage):    {len(broken):3d}/{len(false_flag)}  {pct(len(broken), len(false_flag))}')
    print(f'  NET broken (EX-pass -> EX-fail):             -{len(broken)} turns')

    # ---- project to full dev by base rate (316 EX-fail / 879 EX-pass) ----
    BASE_FAIL, BASE_PASS = 316, 879
    rep_rate = len(repaired) / len(err) if err else 0
    brk_rate = len(broken) / len(ok_real) if ok_real else 0
    proj_rep = rep_rate * BASE_FAIL
    proj_brk = brk_rate * BASE_PASS
    print('\n' + '=' * 70)
    print('PROJECTED FULL-DEV EFFECT  (apply self-verify loop to every turn)')
    print('=' * 70)
    print(f'  projected repaired:  +{proj_rep:.0f}   ( {pct(len(repaired), len(err))} of {BASE_FAIL} EX-fail )')
    print(f'  projected broken:    -{proj_brk:.0f}   ( {pct(len(broken), len(ok_real))} of {BASE_PASS} EX-pass )')
    net = proj_rep - proj_brk
    print(f'  projected NET EX turns: {net:+.0f}   ( {net / 1195 * 100:+.2f} pp on 1195 turns )')
    print('  => self-verify is worth deploying only if this net is clearly positive.')


# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--log_dir', default=LOG_DIR)
    ap.add_argument('--model', default='deepseek-v4-pro', help='judge/rewriter model')
    ap.add_argument('--api_key', default=None)
    ap.add_argument('--base_url', default='https://api.deepseek.com')
    ap.add_argument('--n', type=int, default=150, help='samples PER group')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--exec_feedback', action='store_true',
                    help='run the candidate SQL and feed execution evidence to the judge')
    args_cli = ap.parse_args()

    api_key = (args_cli.api_key or os.environ.get('DEEPSEEK_API_KEY')
               or os.environ.get('OPENAI_API_KEY'))
    args = build_args(args_cli.model, api_key, args_cli.base_url)
    args.exec_feedback = args_cli.exec_feedback         # thread the flag into self_check

    preflight(args)                       # abort loudly on bad key/url before the long run
    print('Building schema prompts (PromptMaker) ...')
    prompt_maker = PromptMaker(args)

    pool = load_pool(args_cli.log_dir)
    err_grp, ok_grp = sample_groups(pool, args_cli.n, args_cli.seed)
    samples = err_grp + ok_grp
    print(f'Sampled {len(err_grp)} EX-fail + {len(ok_grp)} EX-pass = {len(samples)} turns '
          f'(judge model: {args_cli.model})')

    # model-specific filename so runs don't overwrite each other; exec_feedback gets its own
    safe_model = re.sub(r'[^a-zA-Z0-9._-]', '_', args_cli.model)
    suffix = '__exec' if args_cli.exec_feedback else ''
    out_path = os.path.join(args_cli.log_dir, f'self_verify_results__{safe_model}{suffix}.json')
    results, done = [], set()
    if args_cli.resume and os.path.exists(out_path):
        with open(out_path, encoding='utf-8') as f:
            results = json.load(f)
        done = {(r['dialog_id'], r['turn_id']) for r in results}
        print(f'Resuming: {len(done)} already done')

    for i, rec in enumerate(samples):
        key = (rec['dialog_id'], rec['turn_id'])
        if key in done:
            continue
        grp = 'ERR ' if rec['is_ex_fail'] else 'OK  '
        print(f'[{i + 1:3d}/{len(samples)}] {grp} {rec["dialog_id"]}-{rec["turn_id"]} db={rec["db_id"]}',
              end='  ', flush=True)
        res = run_record(prompt_maker, args, rec)
        results.append(res)
        done.add(key)
        verdict = 'FLAG' if res['flagged'] else 'ok'
        print(f'-> {verdict}  orig_ex={int(res["orig_ex_pass"])} final_ex={int(res["final_ex_pass"])}')
        with open(out_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)

    report(results)
    print(f'\nPer-sample results saved -> {out_path}')


if __name__ == '__main__':
    main()
