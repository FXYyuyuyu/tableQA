#!/usr/bin/env python3
"""e064: two-channel retrieval (user's multi-turn design). Channel-1 = operation/question-similar demos
(current retrieval, the +1.24 lever). Channel-2 = OPERATION-TRANSITION demos: examples matching the same
(prev-op -> cur-op) transition, rendered as full prev_q/prev_sql -> cur_q/cur_sql transition patterns, so
the model sees HOW this kind of follow-up transforms the query. A=ch1-only vs B=ch1+ch2, same turns, both
via DashScope API (relative delta transfers to local; API ~-1.5pp absolute).

Usage: DASHSCOPE_API_KEY=... PYTHONPATH=src:. python src/experiments/e064_transition/two_channel.py [--n 250]
"""
import argparse, json, os, sys
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.join(os.getcwd(), 'src'))
from t2sql.genutil import ex_correct
from mtsql.gen.structured import StructuredPrompter
from mtsql.gen.parser import structured_postprocess
from mtsql.llm.dashscope_client import DashScopeClient
from mtsql.schema.value_index import build_value_map, snap_literals
from mtsql.planning.transition import TransitionIndex, classify_op, _toks, render_demos


def load(run):
    d = {}
    for l in open(f'src/runs/{run}/traces.jsonl', encoding='utf-8'):
        if l.strip():
            t = json.loads(l); d[(str(t['dialog_id']), t['turn_id'])] = t
    return d


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--n', type=int, default=250)
    ap.add_argument('--workers', type=int, default=6); a = ap.parse_args()
    e017 = load('e017_think_qwen')
    by = {}
    for (d, ti), t in e017.items():
        by.setdefault(d, {})[ti] = t
    # focus on multi-turn turns (ti>0) where transitions matter
    keys = [k for k in sorted(e017, key=lambda k: (int(k[0]), k[1])) if k[1] > 0][:a.n]

    idx = TransitionIndex('sparc')
    for op, items in idx.buckets.items():
        for e in items:
            e.setdefault('_prevop', classify_op(e['prev_q']))

    cfg = SimpleNamespace(dataset='sparc', model='qwen3-8b', api_key='x', base_url='x', run_dir='/tmp/_e064',
                          prompt_mode='structured', history_mode='response', structured_demos=True,
                          component_edit=False, rolestate=False, skeleton=False, query_plan=False,
                          multiplicity_rule=False, schema_mode='ddl', transition_k=6, transition_iso=False,
                          transition_reasoning=False, transition_embed=False, transition_hybrid=False,
                          transition_derive=False, transition_skeleton=False, proj_conv=False)
    os.makedirs('/tmp/_e064', exist_ok=True)
    pm = StructuredPrompter(cfg)          # transition_k=6 -> channel-1 auto-injected in build()
    llm = DashScopeClient(model='qwen3-8b', think=True)
    _vm = {}

    def snap(sql, db):
        if db not in _vm:
            _vm[db] = build_value_map(os.path.join('data', 'sparc', 'database', db, db + '.sqlite'))
        try:
            return snap_literals(sql, _vm[db]) or sql
        except Exception:
            return sql

    def ch2_demos(cur_q, prev_q, k=3):
        """channel-2: same (prev-op -> cur-op) transition, ranked by context-pair token overlap."""
        cop, pop = classify_op(cur_q), classify_op(prev_q)
        pool = [e for e in idx.buckets.get(cop, []) if e.get('_prevop') == pop]
        if not pool:
            return ''
        qt = _toks(cur_q) | _toks(prev_q)
        pool = sorted(pool, key=lambda e: -len(qt & (_toks(e['cur_q']) | _toks(e['prev_q']))))[:k]
        lines = [f'Same-transition examples ({pop}->{cop}: how this kind of follow-up transforms the query):']
        for i, e in enumerate(pool, 1):
            lines.append(f'Example {i}:\n  Prev Q: {e["prev_q"]}\n  Prev SQL: {e["prev_sql"]}\n'
                         f'  Follow-up Q: {e["cur_q"]}\n  Correct SQL: {e["cur_sql"]}')
        return '\n'.join(lines) + '\n'

    def run_turn(k):
        d, ti = k
        t = e017[k]; db, gold = t['db_id'], t['gold']
        inter = [{'utterance': by[d][j]['question'], 'query': by[d][j]['response']}
                 for j in range(ti) if j in by[d]] + [{'utterance': t['question']}]
        msgs = pm.build(db, inter)                       # includes channel-1 (transition_k=6) + question
        prev_q = by[d][ti - 1]['question'] if (ti - 1) in by[d] else ''
        # condition A = ch1 only (msgs as-is)
        # condition B = prepend channel-2 transition demos into the last user message
        msgsB = [dict(m) for m in msgs]
        ch2 = ch2_demos(t['question'], prev_q)
        if ch2:
            msgsB[-1]['content'] = ch2 + '\n' + msgsB[-1]['content']

        def gen(ms):
            try:
                resp = llm.chat(ms, max_tokens=4000, think=True)
                sql = structured_postprocess(resp, os.path.join('data', 'sparc', 'database-testsuite', db, db + '.sqlite'))
                return snap(sql, db)
            except Exception:
                return ''
        sa, sb = gen(msgs), gen(msgsB)
        return k, bool(ex_correct(sa, gold, db)), bool(ex_correct(sb, gold, db))

    A = B = n = wB = wA = 0
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        for k, aok, bok in ex.map(run_turn, keys):
            n += 1; A += aok; B += bok; wB += (bok and not aok); wA += (aok and not bok)
            if n % 50 == 0:
                print(f'  {n}/{len(keys)}: A(ch1) {100*A/n:.1f}  B(ch1+ch2) {100*B/n:.1f}', flush=True)
    chi = (wB - wA) ** 2 / max(wB + wA, 1)
    print(f'\n=== {n} multi-turn turns (API, relative) ===')
    print(f'  A ch1-only        : {100*A/n:.2f}')
    print(f'  B ch1+transition  : {100*B/n:.2f}   (Δ {100*(B-A)/n:+.2f})')
    print(f'  B-only-right {wB} / A-only-right {wA}  McNemar χ²={chi:.2f} ({"SIG" if chi>3.84 else "n.s."})')


if __name__ == '__main__':
    main()
