#!/usr/bin/env python3
"""e066 Memo-SQL (user): retrieve ERROR-FIX pairs (not just success examples) and inject as "common
pitfalls" at generation time, so the model avoids known traps. On top of e055 (retrieval works +1.24).
Memory = e017 dev errors (question, wrong_sql, gold_sql); retrieval leave-one-DIALOG-out (no leakage
within a dialog) by question token overlap. Tests whether experience-driven error lessons help beyond
the success-example retrieval already in e055.

Usage: PYTHONPATH=src:. python src/experiments/e066_memosql/memo_test.py [--n 1203]
"""
import argparse, json, os, re, sys
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.join(os.getcwd(), 'src'))
from t2sql.genutil import ex_correct
from mtsql.gen.structured import StructuredPrompter
from mtsql.gen.parser import structured_postprocess
from mtsql.llm.client import LLMClient
from mtsql.schema.value_index import build_value_map, snap_literals

STOP = set('what which who whose how many the a an of in on for to is are was list show give find all and or with by name names number those these them'.split())
def toks(s): return {w for w in re.findall(r'[a-z][a-z0-9]+', (s or '').lower()) if w not in STOP and len(w) > 2}

def load(run):
    d = {}
    for l in open(f'src/runs/{run}/traces.jsonl', encoding='utf-8'):
        if l.strip():
            t = json.loads(l); d[(str(t['dialog_id']), t['turn_id'])] = t
    return d

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--n', type=int, default=1203); a = ap.parse_args()
    e017 = load('e017_think_qwen'); e055 = load('e055_retr_k6')
    by = {}
    for (d, ti), t in e017.items():
        by.setdefault(d, {})[ti] = t
    # build error memory from e017 dev errors
    MEM = []  # (dialog_id, qtoks, question, wrong_sql, gold_sql)
    for k, t in e017.items():
        if not ex_correct(t['pred_sql'], t['gold'], t['db_id']):
            MEM.append((k[0], toks(t['question']), t['question'], ' '.join(t['pred_sql'].split()), ' '.join(t['gold'].split())))
    print(f'error memory size: {len(MEM)}', flush=True)
    keys = sorted(e055, key=lambda k: (int(k[0]), k[1]))[:a.n]

    cfg = SimpleNamespace(dataset='sparc', model='Qwen3-8B', api_key='DUMMY_KEY', base_url='http://localhost:8017/v1',
                          run_dir='/tmp/_e066', prompt_mode='structured', history_mode='response', structured_demos=True,
                          component_edit=False, rolestate=False, multiplicity_rule=False, skeleton=False, query_plan=False,
                          schema_mode='ddl', transition_k=6, transition_iso=False, transition_reasoning=False,
                          transition_embed=False, transition_hybrid=False, transition_bm25=False, transition_derive=False,
                          soft_shape=False, proj_conv=False)
    os.makedirs('/tmp/_e066', exist_ok=True)
    pm = StructuredPrompter(cfg)
    llm = LLMClient('Qwen3-8B', 'http://localhost:8017/v1', 'DUMMY_KEY', think=True)
    _vm = {}
    def snap(sql, db):
        if db not in _vm:
            _vm[db] = build_value_map(os.path.join('data', 'sparc', 'database', db, db + '.sqlite'))
        try: return snap_literals(sql, _vm[db]) or sql
        except Exception: return sql

    def pitfalls(k):
        d, ti = k; q = toks(e017[k]['question'])
        scored = [(len(q & m[1]), m) for m in MEM if m[0] != d and (q & m[1])]  # leave-one-dialog-out
        scored.sort(key=lambda x: -x[0])
        top = [m for _, m in scored[:3]]
        if not top: return ''
        lines = ['Common PITFALLS on similar past questions (a wrong SQL and its correction — avoid the mistake):']
        for m in top:
            lines.append(f"  Q: {m[2]}\n    WRONG: {m[3]}\n    CORRECT: {m[4]}")
        return '\n'.join(lines) + '\n\n'

    def run_turn(k):
        d, ti = k; t = e017[k]; db, gold = t['db_id'], t['gold']
        inter = [{'utterance': by[d][j]['question'], 'query': by[d][j]['response']} for j in range(ti) if j in by[d]] + [{'utterance': t['question']}]
        msgs = pm.build(db, inter)
        pf = pitfalls(k)
        if pf:
            msgs[-1]['content'] = pf + msgs[-1]['content']
        try:
            resp = llm.chat(msgs, max_tokens=4000)
            sql = structured_postprocess(resp, os.path.join('data', 'sparc', 'database-testsuite', db, db + '.sqlite'))
            sql = snap(sql, db)
        except Exception:
            sql = ''
        return k, bool(ex_correct(sql, gold, db)), bool(ex_correct(e055[k]['pred_sql'], gold, db))

    mo = ro = n = 0
    with ThreadPoolExecutor(max_workers=8) as ex:
        done = 0
        for k, m, r in ex.map(run_turn, keys):
            n += 1; mo += m; ro += r; done += 1
            if done % 200 == 0: print(f'  {done}/{len(keys)}: memo {100*mo/n:.1f} vs retrieval {100*ro/n:.1f}', flush=True)
    print(f'\n=== {n} turns ===')
    print(f'  Memo-SQL (retrieval+error-lessons): {100*mo/n:.2f}')
    print(f'  retrieval baseline (e055)          : {100*ro/n:.2f}   (Δ {100*(mo-ro)/n:+.2f})')

if __name__ == '__main__':
    main()
