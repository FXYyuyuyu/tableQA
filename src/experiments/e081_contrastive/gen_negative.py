#!/usr/bin/env python3
"""e081 step 40b: generate a NEGATIVE-EXAMPLE candidate on SParC dev.

Controlled variant of e055 (think + transition retrieval k=6): identical prompt, plus a block of
the model's OWN past mistakes on SIMILAR TRAIN questions - the wrong SQL, the correct SQL, and a
one-line diagnosis - with an instruction to avoid that error type. Negatives come from the TRAIN
split only (train and dev DBs are disjoint), so this stays gold-free at inference.

Causal: history is the model's own previous predictions from THIS run, not gold.
Persists full responses so the run can be re-analysed. Aborts if API failures exceed 1%.
"""
import argparse, json, os, re, sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.join(os.getcwd(), 'src'))
from mtsql.gen.structured import StructuredPrompter
from mtsql.gen.parser import structured_postprocess
from mtsql.llm.dashscope_client import DashScopeClient
from mtsql.schema.value_index import build_value_map, snap_literals
from mtsql.planning.transition import classify_op, _toks

NEG = [json.loads(l) for l in open('src/experiments/e081_contrastive/negatives.jsonl',
                                   encoding='utf-8')]
BUCK = defaultdict(list)
for n in NEG: BUCK[n['op']].append(n)


def neg_block(q, k=3, min_ov=1):
    """only show negatives that actually share content words with the current question -
    a zero-overlap negative is pure noise in the prompt"""
    op = classify_op(q); pool = BUCK.get(op, [])
    if not pool: return ''
    qt = _toks(q)
    scored = [(len(qt & _toks(e['question'])), e) for e in pool]
    scored = [(s_, e) for s_, e in scored if s_ >= min_ov]
    if not scored: return ''
    top = [e for _, e in sorted(scored, key=lambda x: -x[0])[:k]]
    out = ['Common mistakes made on SIMILAR questions (DO NOT repeat these error types):']
    for i, e in enumerate(top, 1):
        out.append(f'Mistake {i}: for "{e["question"]}"\n'
                   f'  WRONG:   {e["wrong"]}\n'
                   f'  CORRECT: {e["gold"]}\n'
                   f'  The error was: {e["why"]}')
    out.append('Before answering, check your query against these error types.')
    return '\n'.join(out) + '\n\n'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=14)
    ap.add_argument('--k', type=int, default=3)
    ap.add_argument('--out', default='src/runs/e082_negative')
    a = ap.parse_args()
    ref = {}
    for l in open('src/runs/e017_think_qwen/traces.jsonl', encoding='utf-8'):
        if l.strip():
            t = json.loads(l); ref[(str(t['dialog_id']), t['turn_id'])] = t
    by = defaultdict(dict)
    for (d, ti), t in ref.items(): by[d][ti] = t
    os.makedirs(a.out, exist_ok=True)

    base = dict(dataset='sparc', model='qwen3-8b', api_key='x', base_url='x', run_dir=a.out,
                prompt_mode='structured', history_mode='response', structured_demos=True,
                component_edit=False, rolestate=False, skeleton=False, query_plan=False,
                multiplicity_rule=False, schema_mode='ddl', transition_k=6, transition_iso=False,
                transition_reasoning=False, transition_embed=False, transition_hybrid=False,
                transition_bm25=False, transition_derive=False, transition_skeleton=False,
                transition_turnaware=False, transition_prevq=False, proj_conv=False)
    pm = StructuredPrompter(SimpleNamespace(**base))
    llm = DashScopeClient(model='qwen3-8b', think=True)
    _vm = {}

    def snap(sql, db):
        if db not in _vm:
            _vm[db] = build_value_map(os.path.join('data', 'sparc', 'database', db, db + '.sqlite'))
        try: return snap_literals(sql, _vm[db]) or sql
        except Exception: return sql

    fails = [0]

    def run_dialog(d):
        """one dialogue is sequential (causal history); dialogues run concurrently"""
        recs = []; hist = []
        for ti in sorted(by[d]):
            t = by[d][ti]; db = t['db_id']
            inter = [{'utterance': h['q'], 'query': h['resp']} for h in hist] + \
                    [{'utterance': t['question']}]
            msgs = [dict(m) for m in pm.build(db, inter)]
            blk = neg_block(t['question'], a.k)
            if blk: msgs[-1]['content'] = blk + msgs[-1]['content']
            try:
                resp = llm.chat(msgs, max_tokens=4000, think=True)
            except Exception as e:
                fails[0] += 1; resp = ''
            sql = ''
            if resp:
                sql = structured_postprocess(
                    resp, os.path.join('data', 'sparc', 'database-testsuite', db, db + '.sqlite'))
                sql = snap(sql, db)
            hist.append({'q': t['question'], 'resp': resp})
            recs.append({'dialog_id': t['dialog_id'], 'turn_id': ti, 'db_id': db,
                         'question': t['question'], 'gold': t['gold'], 'pred_sql': sql,
                         'response': resp, 'neg_block': blk[:400]})
        return recs

    dl = sorted(by, key=lambda x: int(x))
    n = 0
    with open(os.path.join(a.out, 'traces.jsonl'), 'w', encoding='utf-8') as f, \
         ThreadPoolExecutor(max_workers=a.workers) as ex:
        for recs in ex.map(run_dialog, dl):
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + '\n'); n += 1
            f.flush()
            if n % 100 < len(recs):
                print(f'  {n}/1203  失败 {fails[0]}', flush=True)
                if fails[0] > 0.01 * n and n > 100:
                    print('  !! 失败率 >1%,中止'); break
    print(f'DONE n={n} 失败 {fails[0]}  -> {a.out}/traces.jsonl', flush=True)


if __name__ == '__main__':
    main()
