#!/usr/bin/env python3
"""e085: PLAN-CARRYING, EDIT-BASED generation (one call per turn).

Design notes (why this is not e084):
  * ONE call. The PLAN and the SQL are produced in the SAME reasoning pass, so the plan is an output
    artifact the model can still revise while writing SQL - not a pre-commitment made before the SQL
    context exists. e084 failed precisely because committing to the projection first locked in a
    misreading (projection match with gold fell 51.1% -> 37.2%).
  * The PLAN is the CARRIED STATE. A follow-up turn is asked for an EDIT to the previous plan, then
    the resulting full plan, then the SQL. This puts the multi-turn delta on an explicit, editable
    interpretation object rather than leaving it implicit in prose history.
  * History keeps the previous SQL line as well: M2 established that the previous SQL supplies exact
    structure and value anchoring worth ~+0.92, which NL-only history throws away. The plan adds the
    interpretation state on top of it; the <think> block is dropped.

Plan slots follow the measured error distribution (projection 71.5% of all candidate differences,
tables/joins 25-32%, filters 15%, aggregation 12%), so every axis that actually goes wrong has a
named, editable slot.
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

PLAN_SPEC = """Before the SQL, write a PLAN with exactly these six labelled lines:
PLAN
  ENTITY:  what one output row stands for (e.g. "an airline", "a department with its head")
  TABLES:  tables used and how they join, e.g. "airlines JOIN flights ON airlines.uid=flights.Airline"
  FILTERS: one condition per item, separated by " ; " - or "none"
  OUTPUT:  the exact columns of the answer, in order - or "ALL" for the whole entity
  AGG:     "none", or e.g. "count(*) grouped by department.name"
  ORDER:   "none", or e.g. "count desc limit 1"
Then output the SQL on one line starting with "SQL: ".
The PLAN and the SQL must agree; if while writing the SQL you find the plan wrong, fix the PLAN
line and keep them consistent."""

EDIT_SPEC = """This is a follow-up. You are given the PLAN committed for the previous turn.
First write EDIT: the minimal changes the CURRENT question makes to that plan, one per item,
separated by " ; ". Use these forms:
  +FILTER <cond>   -FILTER <cond>   OUTPUT=<cols|ALL>   AGG=<...>   ORDER=<...>
  TABLES=<...>     ENTITY=<...>     (write "EDIT: none" if nothing changes)
Keep everything the question does not change - in particular, if the question only narrows or
reorders the previous answer, do NOT change OUTPUT.
Then write the resulting full PLAN (all six lines), then the SQL."""


def plan_of(txt):
    """Collect the six labelled plan lines. On follow-up turns the model usually drops the "PLAN"
    header and emits the lines directly, so key off the labels, not the header - and take the LAST
    occurrence of each label (the model may restate the previous plan before the updated one)."""
    t = re.sub(r'(?s)<think>.*?</think>', '', txt or '')
    t = t.split('\nSQL:')[0]
    slots = {}
    for line in t.splitlines():
        line = line.strip()
        m = re.match(r'^(ENTITY|TABLES|FILTERS|OUTPUT|AGG|ORDER)\s*:\s*(.*)$', line, re.I)
        if m: slots[m.group(1).upper()] = f'{m.group(1).upper()}: {m.group(2).strip()}'
    return '\n'.join(slots[k] for k in ('ENTITY', 'TABLES', 'FILTERS', 'OUTPUT', 'AGG', 'ORDER')
                      if k in slots)


def edit_of(txt):
    t = re.sub(r'(?s)<think>.*?</think>', '', txt or '')
    m = re.search(r'^\s*EDIT\s*:?\s*(.+)$', t, re.M)
    return m.group(1).strip()[:300] if m else ''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=18)
    ap.add_argument('--out', default='src/runs/e085_planedit')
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

    fails = [0]
    VDB = lambda db: os.path.join('data', 'sparc', 'database-testsuite', db, db + '.sqlite')

    def run_dialog(d):
        recs = []; hist = []          # {q, plan, sql}
        for ti in sorted(by[d]):
            t = by[d][ti]; db = t['db_id']
            # history carries PLAN + final SQL (not the think), per the design note above
            inter = [{'utterance': h['q'],
                      'query': f'PLAN\n{h["plan"]}\nSQL: {h["sql"]}' if h['plan']
                               else f'SQL: {h["sql"]}'} for h in hist] + \
                    [{'utterance': t['question']}]
            msgs = [dict(m) for m in pm.build(db, inter)]
            if hist and hist[-1]['plan']:
                head = (f'PLAN committed for the previous turn:\n{hist[-1]["plan"]}\n\n'
                        f'{EDIT_SPEC}\n\n')
            else:
                head = PLAN_SPEC + '\n\n'
            msgs[-1]['content'] = head + msgs[-1]['content']
            try:
                resp = llm.chat(msgs, max_tokens=4000, think=True)
            except Exception:
                fails[0] += 1; resp = ''
            sql = snap(structured_postprocess(resp, VDB(db)), db) if resp else ''
            pl = plan_of(resp)
            if not pl and hist:                       # plan missing -> carry the previous one
                pl = hist[-1]['plan']
            hist.append({'q': t['question'], 'plan': pl, 'sql': sql})
            recs.append({'dialog_id': t['dialog_id'], 'turn_id': ti, 'db_id': db,
                         'question': t['question'], 'gold': t['gold'], 'pred_sql': sql,
                         'plan': pl, 'edit': edit_of(resp), 'response': resp})
        return recs

    dl = sorted(by, key=lambda x: int(x))
    if a.limit_dialogs: dl = dl[:a.limit_dialogs]
    n = np_ = 0
    with open(os.path.join(a.out, 'traces.jsonl'), 'w', encoding='utf-8') as f, \
         ThreadPoolExecutor(max_workers=a.workers) as ex:
        for recs in ex.map(run_dialog, dl):
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + '\n'); n += 1; np_ += bool(r['plan'])
            f.flush()
            if n % 100 < len(recs):
                print(f'  {n}/1203  有PLAN {100*np_/max(n,1):.0f}%  失败 {fails[0]}', flush=True)
                if fails[0] > 0.01 * n and n > 100:
                    print('  !! 失败率 >1%,中止'); break
    print(f'DONE n={n}  有PLAN {np_} ({100*np_/max(n,1):.1f}%)  失败 {fails[0]}', flush=True)


if __name__ == '__main__':
    main()
