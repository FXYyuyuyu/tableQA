#!/usr/bin/env python3
"""e084 (plan B, revised): DENOTATION-FIRST - commit to the ANSWER SHAPE before writing SQL.

Not coreference resolution. The audit says the dominant disagreement is the PROJECTION (71.5% of all
differences between the picked-wrong and the correct candidate; 35% of them differ in projection and
nothing else), and that the model never hedges when it misreads (hedging-word density AUC = 0.500).
So the intervention makes the projection decision EXPLICIT and SEPARATE, before any SQL exists:

  stage 1  state, in words, what the answer table must contain: which entity the rows are,
           exactly which attributes are output, one row or many, aggregated or not
  stage 2  write SQL that produces exactly that table (the spec is carried in, the SQL must match)

Changes the reasoning flow (so it should decorrelate) and forces different candidates to commit to
DIFFERENT EXPLICIT readings rather than silently diverging. Causal history throughout.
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

SPEC_SYS = (
    'You decide WHAT THE ANSWER TABLE must contain for the current question in a dialogue over a '
    'database. You do NOT write SQL in this step.'
)
SPEC_ASK = (
    'Describe the answer table the CURRENT question asks for. Be decisive - pick one reading.\n'
    'ROWS: what does one row of the answer stand for (which entity, restricted how)?\n'
    'COLUMNS: exactly which attributes are output, in order. If the question names an attribute, '
    'output that attribute only. If it asks for the whole entity ("what/who are the X", '
    '"show/list the X"), say ALL.\n'
    '  Follow-up convention: if the current question only NARROWS or REORDERS the previous answer '
    '("of these, which ...", "which of them ...", "sort those by ..."), keep the SAME COLUMNS as the '
    'previous answer table - do not switch from ALL to a named list or the reverse. Only change '
    'COLUMNS when the question names a different attribute.\n'
    'CARDINALITY: one row, or many?\n'
    'AGGREGATED: yes (a count/sum/avg over groups) or no (a list of records)?\n'
    'Answer in exactly those four labelled lines, nothing else.'
)


def spec_prompt(db, hist, question):
    h = ''
    if hist:
        h = 'Dialogue so far:\n' + '\n'.join(
            f'Q{i+1}: {x["q"]}\nanswer table {i+1}: {x["spec"]}' for i, x in enumerate(hist)) + '\n\n'
    return [{'role': 'system', 'content': SPEC_SYS},
            {'role': 'user', 'content': f'Database: {db}\n\n{h}CURRENT question: {question}\n\n{SPEC_ASK}'}]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=18)
    ap.add_argument('--out', default='src/runs/e084_denotation')
    ap.add_argument('--limit_dialogs', type=int, default=0)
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

    def clean(txt):
        return re.sub(r'(?s)<think>.*?</think>', '', txt or '').strip()

    fails = [0]
    VDB = lambda db: os.path.join('data', 'sparc', 'database-testsuite', db, db + '.sqlite')

    def run_dialog(d):
        recs = []; hist = []
        for ti in sorted(by[d]):
            t = by[d][ti]; db = t['db_id']
            # ---- stage 1: commit to the answer shape ----
            try:
                r1 = llm.chat(spec_prompt(db, hist, t['question']), max_tokens=1200, think=True)
            except Exception:
                fails[0] += 1; r1 = ''
            spec = clean(r1)[:600]
            # ---- stage 2: SQL that produces exactly that table ----
            inter = [{'utterance': h['q'], 'query': h['resp']} for h in hist] + \
                    [{'utterance': t['question']}]
            msgs = [dict(m) for m in pm.build(db, inter)]
            if spec:
                msgs[-1]['content'] = (
                    'You have already decided what the answer table must contain:\n'
                    f'{spec}\n\n'
                    'Write SQL that produces EXACTLY that table - the COLUMNS line fixes the SELECT '
                    'list, the CARDINALITY and AGGREGATED lines fix whether you aggregate or limit. '
                    'Do not output columns the spec does not list.\n\n') + msgs[-1]['content']
            try:
                r2 = llm.chat(msgs, max_tokens=4000, think=True)
            except Exception:
                fails[0] += 1; r2 = ''
            sql = snap(structured_postprocess(r2, VDB(db)), db) if r2 else ''
            hist.append({'q': t['question'], 'spec': spec.replace('\n', ' | ')[:200], 'resp': r2})
            recs.append({'dialog_id': t['dialog_id'], 'turn_id': ti, 'db_id': db,
                         'question': t['question'], 'gold': t['gold'], 'pred_sql': sql,
                         'spec': spec, 'spec_response': r1, 'response': r2})
        return recs

    dl = sorted(by, key=lambda x: int(x))
    if a.limit_dialogs: dl = dl[:a.limit_dialogs]
    n = 0
    with open(os.path.join(a.out, 'traces.jsonl'), 'w', encoding='utf-8') as f, \
         ThreadPoolExecutor(max_workers=a.workers) as ex:
        for recs in ex.map(run_dialog, dl):
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + '\n'); n += 1
            f.flush()
            if n % 100 < len(recs):
                print(f'  {n}/1203  失败 {fails[0]}', flush=True)
                if fails[0] > 0.01 * 2 * n and n > 100:
                    print('  !! 失败率 >1%,中止'); break
    print(f'DONE n={n} 失败 {fails[0]}  -> {a.out}/traces.jsonl', flush=True)


if __name__ == '__main__':
    main()
