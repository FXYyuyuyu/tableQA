#!/usr/bin/env python3
"""
[NEW] Stage-2a: backward-revision EXISTENCE PROOF (future-aware regeneration).

Backward revision = use LATER-turn evidence to fix an EARLIER turn. To prove the headroom exists
without the re-attach problem, we regenerate each turn t under two conditions that differ ONLY in
whether the upcoming questions q_{t+1..T} are visible:
  PAST   : normal CoE prompt (history + current question)            [= what greedy sees]
  FUTURE : same prompt + the upcoming follow-up questions as context [oracle: future visible]
History is held at GOLD for BOTH conditions (a control), so the only variable is future visibility.
If FUTURE EX > PAST EX — especially turns where PAST was wrong but FUTURE is correct — then later
evidence can fix an earlier turn, i.e. backward revision has real headroom.

Usage:
    python scripts/future_aware_regen.py --n_dialogs 150 \
      --model deepseek-v4-pro --api_key sk-... --base_url https://api.deepseek.com
"""
import argparse
import copy
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from util.prompt import PromptMaker
from util.example import Example
from t2sql import llm, schema as schema_mod, dbcontent
from t2sql.genutil import postprocess, ex_correct

COE_LOG = 'log/sparc/deepseek-v4-pro__seed_42__eot_pf__content_3__db_4__shot_per_db_4__coe'


def build_args(model, api_key, base_url):
    return SimpleNamespace(dataset='sparc', api_doc=False, pf='eot', content=3, dca=False,
                           db=4, shot_per_db=4, static=16, coe=True, seed=42,
                           gpt=model, api_key=api_key, base_url=base_url, log_path=COE_LOG)


def inject(messages, block, future_qs):
    """Append schema enrich + (optional) upcoming-question hint to the current db's schema/last msg."""
    if block:
        for m in reversed(messages):
            if 'Database schema:' in m.get('content', ''):
                m['content'] += '\n' + block
                break
    if future_qs:
        hint = ('\n(Upcoming follow-up questions later in THIS conversation, for context only — do '
                'not answer them now, but choose tables/columns/values consistent with where the '
                'dialogue is going: ' + ' | '.join(future_qs) + ')')
        messages[-1]['content'] += hint
    return messages


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='deepseek-v4-pro')
    ap.add_argument('--api_key', default=os.environ.get('DEEPSEEK_API_KEY'))
    ap.add_argument('--base_url', default='https://api.deepseek.com')
    ap.add_argument('--n_dialogs', type=int, default=150)
    ap.add_argument('--temperature', type=float, default=0.0)
    ap.add_argument('--schema_enrich', action='store_true', default=True)
    ap.add_argument('--no_schema_enrich', dest='schema_enrich', action='store_false')
    a = ap.parse_args()

    args = build_args(a.model, a.api_key, a.base_url)
    Example.configuration('sparc')
    Example.use_database_testsuite()
    train = Example.load_dataset('sparc', 'train')
    dev = Example.load_dataset('sparc', 'dev')[:a.n_dialogs]
    pm = PromptMaker(args)
    shots = pm.get_static_shots(train, args)
    SCH = schema_mod.load()

    n = past_ok = future_ok = fixed = broke = 0      # over turns that HAVE a future
    for i, ex in enumerate(dev):
        db = ex['database_id']
        sch = SCH.get(db, {'by_tab': {}, 'col_type': {}})
        block = dbcontent.enrich_block(db, sch) if a.schema_enrich else ''
        inter, T = [], len(ex['interaction'])
        for j, turn in enumerate(ex['interaction']):
            inter.append({'utterance': turn['utterance']})
            if j < T - 1:                            # only turns with a future
                future_qs = [ex['interaction'][k]['utterance'] for k in range(j + 1, T)]
                base = pm.get_prompt(args, db, inter, shots)
                past = inject(copy.deepcopy(base), block, None)
                future = inject(copy.deepcopy(base), block, future_qs)
                try:
                    p_sql = postprocess(llm.sample(past, a.model, a.api_key, a.base_url, n=1,
                                                   temperature=a.temperature, max_tokens=2000)[0])
                    f_sql = postprocess(llm.sample(future, a.model, a.api_key, a.base_url, n=1,
                                                   temperature=a.temperature, max_tokens=2000)[0])
                except Exception as e:
                    print(f'  warn {i}-{j}: {str(e)[:70]}'); inter[-1]['query'] = turn['query']; continue
                pc = ex_correct(p_sql, turn['query'], db)
                fc = ex_correct(f_sql, turn['query'], db)
                n += 1; past_ok += pc; future_ok += fc
                fixed += (not pc and fc); broke += (pc and not fc)
                if not pc and fc:
                    print(f'  [FIX {i}-{j}] {db} :: {turn["utterance"][:45]}')
            inter[-1]['query'] = turn['query']        # GOLD history control (both conditions share it)

    print(f'\n=== future-aware regeneration (turns with a future, N={n}) ===')
    print(f'  PAST   EX: {100*past_ok/n:.1f}%' if n else 'n/a')
    print(f'  FUTURE EX: {100*future_ok/n:.1f}%' if n else '')
    print(f'  fixed by future (past wrong -> future right): {fixed}')
    print(f'  broken by future (past right -> future wrong): {broke}')
    print(f'  NET earlier-turn EX lift: {100*(future_ok-past_ok)/n:+.1f}pp' if n else '')
    print('  >> clearly positive net = backward-revision headroom is real -> build Stage-2b.')


if __name__ == '__main__':
    main()
