#!/usr/bin/env python3
"""e088/e089: PLAN AS A SOFT PRIOR - the plan carries CONTEXT, not ANSWER SHAPE.

Where this comes from. e085/e086 are the only candidates that clearly break the decorrelation-
accuracy frontier (residual +3.93 / +3.56), so plan-carrying does add real information - but their
accuracy falls monotonically with depth (turn3+ 42.70/44.94 vs e055's 56.18). Two candidate causes
were tested and killed as single variables:
  * TABLES over-specification -- FIXED in e086 (plan table count +0.56 -> +-0.04 vs gold) and worth
    only +2.25 of the 13.48pp turn3+ gap
  * history compression -- REFUTED in e087 (restoring full responses gave +0.00 at turn2 and turn3+)

What is left is the failure mode visible in the residual cases: an explicit slot turns a choice that
end-to-end generation would keep revisable into a commitment made one turn earlier, in the wording of
the earlier question. e.g. Q "count how many for each continent name and id" -> plan
`OUTPUT: Continent,ContId` (question order) -> SQL copies it; gold and e055 both give `ContId,
Continent` (schema order). This is the third isomorphic replication of the same mechanism: e084
(pre-committed projection, gold-projection match 51.1% -> 37.2%) and e039 (structural IR as an SFT
target, gold-H 73.40 -> 66.17).

Projection is exactly the slot that should NOT be pre-committed: it is 71.5% of all inter-candidate
difference, and all three experiments say locking it early is strictly worse.

So: split the plan by what multi-turn state actually IS. Across turns what accumulates is the
CONTEXT - which entity we are talking about, which tables are in play, which conditions are still in
force. The ANSWER SHAPE (columns, aggregation, ordering) is a property of the CURRENT question and
is re-derived every turn anyway. Carry the first, never the second.

Two arms, one variable apart, so the mechanism is isolated rather than confounded:
  --slots 3   ENTITY / TABLES / FILTERS                (drops OUTPUT, AGG, ORDER)
  --slots 5   ENTITY / TABLES / FILTERS / AGG / ORDER  (drops OUTPUT only)
Everything else - history format, EDIT protocol, slot-level merge, deterministic edit application,
TABLES minimality and per-turn re-confirmation - is byte-identical to e086.

Prediction on record before running: turn3+ recovers materially over e086's 44.94, and --slots 3 >=
--slots 5 (if AGG/ORDER also act as premature commitments, dropping them helps too; if they are
genuinely carried context, the arms tie).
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

DESC = {
    'ENTITY':  'what one output row stands for (e.g. "an airline", "a department with its head")',
    'TABLES':  'the MINIMAL set of table names, comma separated - NO join conditions. Include a table\n'
               '           only if one of its columns is needed by the question or by a FILTER, or if it is\n'
               '           needed to connect two tables that are. Never list a table "just in case".',
    'FILTERS': 'one condition per item, separated by " ; " - or "none"',
    'AGG':     '"none", or e.g. "count(*) grouped by department.name"',
    'ORDER':   '"none", or e.g. "count desc limit 1"',
}
SOFT = ("The PLAN records the CONTEXT the conversation has built up, not the answer itself.\n"
        "Do NOT plan the output columns{extra}: choose them while writing the SQL, fresh from what\n"
        "the CURRENT question asks, in whatever order the schema makes natural.")


def specs(slots):
    lines = '\n'.join(f'  {k}:{" " * (8 - len(k))}{DESC[k]}' for k in slots)
    extra = '' if 'AGG' in slots else ', or the aggregation or ordering'
    plan_spec = (f'Before the SQL, write a PLAN with exactly these {len(slots)} labelled lines:\nPLAN\n{lines}\n'
                 f'{SOFT.format(extra=extra)}\n'
                 'Then output the SQL on one line starting with "SQL: ".\n'
                 'The SQL must respect the PLAN; if while writing the SQL you find a PLAN line wrong, fix that\n'
                 'line and keep them consistent.')
    vocab = '  +FILTER <cond>   -FILTER <cond>   +TABLE <t>   -TABLE <t>   ENTITY=<...>'
    if 'AGG' in slots: vocab += '\n  AGG=<...>   ORDER=<...>'
    edit_spec = (f'This is a follow-up. You are given the PLAN committed for the previous turn.\n'
                 'First write EDIT: the minimal changes the CURRENT question makes to that plan, one per item,\n'
                 f'separated by " ; ". Use these forms:\n{vocab}\n'
                 '  (write "EDIT: none" if nothing changes)\n'
                 'Keep everything the question does not change.\n'
                 'RE-CHECK TABLES EVERY TURN: go through the carried table list and DROP with -TABLE any table\n'
                 'whose columns the current question and FILTERS no longer need and which is not needed to\n'
                 'connect two that are. The carried plan is a draft, not a commitment - a table listed last turn\n'
                 'is not evidence it is needed now.\n'
                 f'Then write the resulting full PLAN (all {len(slots)} lines), then the SQL.\n'
                 f'{SOFT.format(extra=extra)}')
    return plan_spec, edit_spec


def parse_slots(txt, slots):
    """Slot values found in a response. The model drops the "PLAN" header on follow-up turns and,
    since the EDIT vocabulary uses "=", sometimes writes plan lines with "=" too - accept either."""
    t = re.sub(r'(?s)<think>.*?</think>', '', txt or '').split('\nSQL:')[0]
    pat = re.compile(r'^\s*(' + '|'.join(slots) + r')\s*[:=]\s*(.*)$', re.I)
    out = {}
    for line in t.splitlines():
        m = pat.match(line)
        if m: out[m.group(1).upper()] = m.group(2).strip()
    return out


def _items(v):
    v = (v or '').strip()
    if not v or v.lower() == 'none': return []
    return [x.strip() for x in v.split(';') if x.strip()]


def apply_edit(sl, edit):
    """The model often declares an edit (+FILTER x, -TABLE y) but then restates the slot unchanged,
    or omits it. Apply the declared ops to the carried value whenever the slot was not restated."""
    for op, slot in (('FILTER', 'FILTERS'), ('TABLE', 'TABLES')):
        adds = re.findall(rf'\+{op}\s+([^;\n]+)', edit or '', re.I)
        dels = re.findall(rf'-{op}\s+([^;\n]+)', edit or '', re.I)
        if not adds and not dels: continue
        sep = ' ; ' if slot == 'FILTERS' else ', '
        cur = _items(sl.get(slot, '')) if slot == 'FILTERS' else \
              [x.strip() for x in (sl.get(slot, '') or '').split(',') if x.strip()]
        for d in dels:
            d = d.strip().rstrip('.').lower()
            cur = [c for c in cur if d not in c.lower()]
        for aa in adds:
            aa = aa.strip().rstrip('.')
            if not any(aa.lower() == c.lower() for c in cur): cur.append(aa)
        sl[slot] = sep.join(cur) if cur else 'none'
    return sl


def plan_of(txt, slots, prev='', edit=''):
    prev_slots = parse_slots(prev, slots) if prev else {}
    cur = parse_slots(txt, slots)
    merged = {k: cur.get(k, prev_slots.get(k, '')) for k in slots}
    stale = {k for k in ('FILTERS', 'TABLES') if k not in cur}
    if stale and edit:
        applied = apply_edit(dict(merged), edit)
        for k in stale: merged[k] = applied[k]
    if not any(merged.values()): return ''
    return '\n'.join(f'{k}: {merged[k]}' for k in slots if merged[k] != '')


def edit_of(txt):
    t = re.sub(r'(?s)<think>.*?</think>', '', txt or '')
    m = re.search(r'^\s*EDIT\s*:?\s*(.+)$', t, re.M)
    return m.group(1).strip()[:300] if m else ''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--slots', type=int, default=3, choices=(3, 5))
    ap.add_argument('--noplan', action='store_true',
                    help='CONTROL ARM: same retrieval config, same API, NO plan protocol - history is '
                         'the full response exactly as runner.py carries it (carried = response). '
                         'This is the missing API-vs-API baseline: the 8-candidate pool is local vLLM '
                         'while every plan variant is DashScope, so plan-vs-original across sources '
                         'confounds the protocol with a ~1.5pp source gap.')
    ap.add_argument('--variant', default='e055',
                    choices=('e055', 'e054', 'e056', 'e057', 'e020'),
                    help='which pool member\'s retrieval config to layer the plan protocol onto. '
                         'e088 was already e055\'s exact config (transition_k=6, all flags off) + '
                         'the plan protocol; converting the rest of the retrieval bloc is the '
                         '"make the improvement modal" test from the gold probe (README 24.5)')
    ap.add_argument('--out', default='')
    ap.add_argument('--limit_dialogs', type=int, default=0)
    ap.add_argument('--resume', action='store_true',
                    help='keep dialogs already generated CLEANLY (all turns present, none empty) '
                         'and regenerate only the rest - the >1%% API failure guard aborts mid-set, '
                         'and a turn whose call failed poisons every later turn of its dialog')
    a = ap.parse_args()
    SLOTS = ('ENTITY', 'TABLES', 'FILTERS') if a.slots == 3 else \
            ('ENTITY', 'TABLES', 'FILTERS', 'AGG', 'ORDER')
    PLAN_SPEC, EDIT_SPEC = specs(SLOTS)
    VAR = {'e055': dict(transition_k=6),
           'e054': dict(transition_k=4),
           'e056': dict(transition_k=8),
           'e057': dict(transition_k=6, transition_embed=True),
           'e020': dict(transition_k=2, transition_iso=True, transition_reasoning=True)}[a.variant]
    out = a.out or (f'src/runs/e091_api_{a.variant}' if a.noplan else
                    (f'src/runs/e08{8 if a.slots == 3 else 9}_plansoft{a.slots}' if a.variant == 'e055'
                     else f'src/runs/e090_plansoft_{a.variant}'))
    ref = {}
    for l in open('src/runs/e017_think_qwen/traces.jsonl', encoding='utf-8'):
        if l.strip():
            t = json.loads(l); ref[(str(t['dialog_id']), t['turn_id'])] = t
    by = defaultdict(dict)
    for (d, ti), t in ref.items(): by[d][ti] = t
    os.makedirs(out, exist_ok=True)

    base = dict(dataset='sparc', model='qwen3-8b', api_key='x', base_url='x', run_dir=out,
                prompt_mode='structured', history_mode='response', structured_demos=True,
                component_edit=False, rolestate=False, skeleton=False, query_plan=False,
                multiplicity_rule=False, schema_mode='ddl', transition_k=6, transition_iso=False,
                transition_reasoning=False, transition_embed=False, transition_hybrid=False,
                transition_bm25=False, transition_derive=False, transition_skeleton=False,
                transition_turnaware=False, transition_prevq=False, proj_conv=False)
    base.update(VAR)
    pm = StructuredPrompter(SimpleNamespace(**base))
    llm = DashScopeClient(model='qwen3-8b', think=True, retries=8, backoff=8)
    _vm = {}

    def snap(sql, db):
        if db not in _vm:
            _vm[db] = build_value_map(os.path.join('data', 'sparc', 'database', db, db + '.sqlite'))
        try: return snap_literals(sql, _vm[db]) or sql
        except Exception: return sql

    fails = [0]
    VDB = lambda db: os.path.join('data', 'sparc', 'database-testsuite', db, db + '.sqlite')

    def run_dialog(d):
        recs = []; hist = []
        for ti in sorted(by[d]):
            t = by[d][ti]; db = t['db_id']
            if a.noplan:
                inter = [{'utterance': h['q'], 'query': h['resp']} for h in hist] + \
                        [{'utterance': t['question']}]
            else:
                inter = [{'utterance': h['q'],
                          'query': f'PLAN\n{h["plan"]}\nSQL: {h["sql"]}' if h['plan']
                                   else f'SQL: {h["sql"]}'} for h in hist] + \
                        [{'utterance': t['question']}]
            msgs = [dict(m) for m in pm.build(db, inter)]
            if a.noplan:
                head = ''
            elif hist and hist[-1]['plan']:
                head = (f'PLAN committed for the previous turn:\n{hist[-1]["plan"]}\n\n{EDIT_SPEC}\n\n')
            else:
                head = PLAN_SPEC + '\n\n'
            msgs[-1]['content'] = head + msgs[-1]['content']
            try:
                resp = llm.chat(msgs, max_tokens=4000, think=True)
            except Exception as e:
                fails[0] += 1; resp = ''
                if fails[0] <= 5: print(f'  API失败: {type(e).__name__}: {str(e)[:160]}', flush=True)
            sql = snap(structured_postprocess(resp, VDB(db)), db) if resp else ''
            if a.noplan:
                ed = ''; pl = ''
            else:
                ed = edit_of(resp)
                pl = plan_of(resp, SLOTS, hist[-1]['plan'] if hist else '', ed)
                if not pl and hist: pl = hist[-1]['plan']
            hist.append({'q': t['question'], 'plan': pl, 'sql': sql, 'resp': resp})
            recs.append({'dialog_id': t['dialog_id'], 'turn_id': ti, 'db_id': db,
                         'question': t['question'], 'gold': t['gold'], 'pred_sql': sql,
                         'plan': pl, 'edit': ed, 'response': resp})
        return recs

    dl = sorted(by, key=lambda x: int(x))
    if a.limit_dialogs: dl = dl[:a.limit_dialogs]
    tp = os.path.join(out, 'traces.jsonl')
    keep = []
    if a.resume and os.path.exists(tp):
        done = defaultdict(list)
        for l in open(tp, encoding='utf-8'):
            if l.strip():
                r = json.loads(l); done[str(r['dialog_id'])].append(r)
        # a dialog is reusable only if every turn is present and none came back empty: a failed call
        # leaves an empty SQL in the history every later turn of that dialog then conditions on
        ok = {d for d, rs in done.items() if len(rs) == len(by[d]) and all(r['pred_sql'] for r in rs)}
        keep = [r for d in sorted(ok, key=int) for r in sorted(done[d], key=lambda x: x['turn_id'])]
        dl = [d for d in dl if d not in ok]
        print(f'  续跑:复用 {len(ok)} 段对话 / {len(keep)} 轮,待生成 {len(dl)} 段', flush=True)
    n = len(keep); np_ = sum(1 for r in keep if r['plan'])
    with open(tp, 'w', encoding='utf-8') as f, \
         ThreadPoolExecutor(max_workers=a.workers) as ex:
        for r in keep: f.write(json.dumps(r, ensure_ascii=False) + '\n')
        f.flush()
        for recs in ex.map(run_dialog, dl):
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + '\n'); n += 1; np_ += bool(r['plan'])
            f.flush()
            if n % 100 < len(recs):
                print(f'  {n}/1203  有PLAN {100*np_/max(n,1):.0f}%  失败 {fails[0]}', flush=True)
                if fails[0] > 0.02 * max(n - len(keep), 1) and n - len(keep) > 100:
                    print('  !! 失败率 >2%,中止'); break
    print(f'DONE n={n}  有PLAN {np_} ({100*np_/max(n,1):.1f}%)  失败 {fails[0]}', flush=True)


if __name__ == '__main__':
    main()
