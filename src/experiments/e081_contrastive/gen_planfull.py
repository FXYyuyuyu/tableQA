#!/usr/bin/env python3
"""e087: single-variable test on top of e086 - is the depth collapse caused by HISTORY COMPRESSION?

e086 fixed the TABLES defect (plan table count now matches gold to +-0.04 at every depth, vs +0.56
before) and turn3+ recovered only +2.25 of the 13.48pp gap. Two candidate causes remain, and this
run separates them:
  (a) history compression - e086 writes 188-310 characters per turn into the history (PLAN + SQL)
      against e055's 2601-3251 (the full response), a ~10x compression that may starve deep turns
  (b) literal slots - the explicit OUTPUT slot makes the model copy the question's surface wording
      (e.g. "continent name and id" -> "Continent, ContId") where the end-to-end model follows the
      convention (gold: "ContId, Continent")

e087 keeps EVERYTHING from e086 and changes ONE thing: the history carries the full response again,
with the PLAN block appended. If turn3+ recovers, (a) is the cause; if not, (b) is.

Original e086 docstring follows.
"""

_ORIGINAL_E086_DOC = """e086: PLAN-CARRYING v2 - four single-purpose fixes to the ONE defect e085's diagnosis found.

e085 broke the decorrelation-accuracy frontier (+3.93 residual, the best of any candidate) but its
accuracy fell monotonically with depth and collapsed at turn3+ (42.70 vs e055's 56.18, McNemar
chi2=5.14 SIG). The diagnosis ruled out the two obvious causes - FILTERS tracked gold at every depth
(-0.08..+0.01) and projection at turn3+ was identical to e055 - and isolated TABLES:

  * the plan over-specifies tables from turn 0 (1.80 vs gold 1.24, +0.56; e055's SQL sits at 1.29)
  * and the model stops revising the slot at depth (TABLES= edits: 93 at turn1 -> 8 at turn3+,
    while OUTPUT= stays at 46), so the surplus is inherited unquestioned into multi-table hard turns

Fixes, all aimed at that slot:
  1. `+TABLE` / `-TABLE` in the EDIT vocabulary, symmetric with `+FILTER` / `-FILTER`
  2. an explicit per-turn re-confirmation instruction for TABLES
  3. TABLES holds only the table SET - no join conditions; the join path is re-derived in the SQL
     each turn (and R1 repairs it deterministically from the FK support set afterwards)
  4. a minimality rule: include a table only if one of its columns appears in OUTPUT or FILTERS,
     or it is needed to connect two tables that do

Original e085 docstring follows.
"""

_ORIGINAL_E085_DOC = """e085: PLAN-CARRYING, EDIT-BASED generation (one call per turn).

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
  TABLES:  the MINIMAL set of table names, comma separated - NO join conditions. Include a table only
           if one of its columns appears in OUTPUT or FILTERS, or if it is needed to connect two
           tables that do. Never list a table "just in case".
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
  +FILTER <cond>   -FILTER <cond>   +TABLE <t>   -TABLE <t>
  OUTPUT=<cols|ALL>   AGG=<...>   ORDER=<...>   ENTITY=<...>
  (write "EDIT: none" if nothing changes)
Keep everything the question does not change - in particular, if the question only narrows or
reorders the previous answer, do NOT change OUTPUT.
RE-CHECK TABLES EVERY TURN: go through the carried table list and DROP with -TABLE any table whose
columns no longer appear in OUTPUT or FILTERS and which is not needed to connect two that do. The
carried plan is a draft, not a commitment - a table listed last turn is not evidence it is needed now.
Then write the resulting full PLAN (all six lines), then the SQL."""


SLOTS = ('ENTITY', 'TABLES', 'FILTERS', 'OUTPUT', 'AGG', 'ORDER')


def parse_slots(txt):
    """Slot values found in a response. The model drops the "PLAN" header on follow-up turns and,
    now that the EDIT vocabulary uses "=", sometimes writes the plan lines with "=" too - so accept
    either separator and key off the labels."""
    t = re.sub(r'(?s)<think>.*?</think>', '', txt or '').split('\nSQL:')[0]
    slots = {}
    for line in t.splitlines():
        m = re.match(r'^\s*(ENTITY|TABLES|FILTERS|OUTPUT|AGG|ORDER)\s*[:=]\s*(.*)$', line, re.I)
        if m: slots[m.group(1).upper()] = m.group(2).strip()
    return slots


def _items(v):
    v = (v or '').strip()
    if not v or v.lower() == 'none': return []
    return [x.strip() for x in v.split(';') if x.strip()]


def apply_edit(slots, edit):
    """The model often declares an edit (+FILTER x, -TABLE y) but then restates the slot unchanged,
    or omits it. Apply the declared ops to the carried value whenever the slot was not restated, so
    the carried state actually reflects the model's own declaration."""
    for op, slot in (('FILTER', 'FILTERS'), ('TABLE', 'TABLES')):
        adds = re.findall(rf'\+{op}\s+([^;\n]+)', edit or '', re.I)
        dels = re.findall(rf'-{op}\s+([^;\n]+)', edit or '', re.I)
        if not adds and not dels: continue
        sep = ' ; ' if slot == 'FILTERS' else ', '
        cur = _items(slots.get(slot, '')) if slot == 'FILTERS' else \
              [x.strip() for x in (slots.get(slot, '') or '').split(',') if x.strip()]
        for d in dels:
            d = d.strip().rstrip('.').lower()
            cur = [c for c in cur if d not in c.lower()]
        for aa in adds:
            aa = aa.strip().rstrip('.')
            if not any(aa.lower() == c.lower() for c in cur): cur.append(aa)
        slots[slot] = sep.join(cur) if cur else 'none'
    return slots


def plan_of(txt, prev='', edit=''):
    """Merge at SLOT level: start from the carried plan, override only the slots this turn restated,
    then apply the declared EDIT ops to any slot the model did not restate."""
    prev_slots = parse_slots(prev) if prev else {}
    cur = parse_slots(txt)
    merged = {k: cur.get(k, prev_slots.get(k, '')) for k in SLOTS}
    stale = {k for k in ('FILTERS', 'TABLES') if k not in cur}
    if stale and edit:
        applied = apply_edit(dict(merged), edit)
        for k in stale: merged[k] = applied[k]
    if not any(merged.values()): return ''
    return '\n'.join(f'{k}: {merged[k]}' for k in SLOTS if merged[k] != '')


def edit_of(txt):
    t = re.sub(r'(?s)<think>.*?</think>', '', txt or '')
    m = re.search(r'^\s*EDIT\s*:?\s*(.+)$', t, re.M)
    return m.group(1).strip()[:300] if m else ''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=18)
    ap.add_argument('--out', default='src/runs/e087_planfull')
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
            # e087: history = the FULL response (as e055 does) with the PLAN block appended,
            # instead of e086's compressed "PLAN + SQL" only. This is the single variable.
            inter = [{'utterance': h['q'],
                      'query': (h['resp'] + (f'\nPLAN\n{h["plan"]}' if h['plan'] else ''))}
                     for h in hist] + [{'utterance': t['question']}]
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
            ed = edit_of(resp)
            pl = plan_of(resp, hist[-1]['plan'] if hist else '', ed)
            if not pl and hist:
                pl = hist[-1]['plan']
            hist.append({'q': t['question'], 'plan': pl, 'sql': sql,
                         'resp': re.sub(r'(?s)<think>.*?</think>', '', resp or '').strip()})
            recs.append({'dialog_id': t['dialog_id'], 'turn_id': ti, 'db_id': db,
                         'question': t['question'], 'gold': t['gold'], 'pred_sql': sql,
                         'plan': pl, 'edit': ed, 'response': resp})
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
