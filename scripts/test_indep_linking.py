#!/usr/bin/env python3
"""[NEW] Test the KEY hypothesis: on turns where the model's SQL picked a WRONG table/column
(schema-linking errors), does an INDEPENDENT schema-linking step — question + schema only, NO
candidate SQL shown — recover the GOLD table/column and avoid the pred's wrong one?

If yes, schema-linking carries information the SQL generation missed -> it is a real semantic
evidence (state.linking) that targets the biggest genuine-error bucket (~58% of true errors).

Selection of turns: reproduces the baseline true-TS schema-linking failures (缺linking + 级联)
from dev_ts.txt + detailed.json (same categorizer as the decomposition).

Usage:
  export DEEPSEEK_API_KEY=sk-...
  python scripts/test_indep_linking.py --n 40 [--model deepseek-v4-pro]
"""
import argparse, json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import scripts.analyze_error_types as A
from sqlglot import exp
from t2sql import schema as schema_mod, dbcontent, llm

D = 'log/sparc/deepseek-v4-pro__seed_42__eot_pf__content_3__db_4__shot_per_db_4__coe'


def elements(sql):  # (tables:set, cols:set) lower-cased
    return A.elements(sql)


def schema_error_turns():
    """Reproduce the 缺linking + 级联 turns (wrong table/col, not artifact)."""
    txt = open(D + '/dev_ts.txt', encoding='utf-8').read()
    fails = re.findall(r'EX fail\nid: (\d+)-(\d+)\n\w+ pred: (.*?)\n\w+ gold: (.*?)\n', txt)
    det = json.load(open(D + '/detailed.json'))

    def lits(sql):
        ast = A._ast(sql)
        return set(str(l.this).strip().lower() for l in ast.find_all(exp.Literal) if l.is_string) if ast is not None else set()

    def wherecols(sql):
        ast = A._ast(sql); w = ast.find(exp.Where) if ast else None
        return set(c.name.lower() for c in w.find_all(exp.Column)) if w else set()

    norm = lambda s: ' '.join(s.split())
    out = []
    for i, j, pred, gold in fails:
        i, j = int(i), int(j)
        dlg = det.get(str(i))
        if dlg is None or j >= len(dlg['turns']):
            continue
        pt, pc = elements(pred); gt, gc = elements(gold)
        if pt is None or gt is None:
            continue
        pl, gl = lits(pred), lits(gold)
        if pl == gl and pl and norm(pred) != norm(gold) and pt == gt:
            continue                                             # padding/case artifact
        if pt == gt and wherecols(pred) == wherecols(gold) and pl == gl:
            continue                                             # projection convention artifact
        wrong_tabs, wrong_cols = pt - gt, pc - gc
        if not (wrong_tabs or wrong_cols):
            continue                                             # logic error, not schema-linking
        turn = dlg['turns'][j]
        out.append({
            'id': f'{i}-{j}', 'db_id': dlg['db_id'],
            'hist': [h['utterance'] for h in turn.get('history', [])],
            'q': turn['utterance'], 'pred': pred, 'gold': gold,
            'gt': gt, 'gc': gc, 'pt': pt, 'pc': pc,
        })
    return out


def schema_str(db_id, sch):
    """Readable schema + representative values (same enrich the generator sees)."""
    lines = []
    for tab, cols in sch['by_tab'].items():
        lines.append(f'  {tab}({", ".join(sorted(cols))})')
    block = dbcontent.enrich_block(db_id, sch)
    return 'Tables:\n' + '\n'.join(lines) + (('\n\n' + block) if block else '')


PROMPT = """You are a schema-linking expert. Given a database schema and a conversational question, \
identify the MINIMAL set of schema elements (tables and columns) needed to answer the CURRENT question. \
Do NOT write SQL. Only map the question's concepts to schema elements.

{schema}

Conversation so far:
{hist}
CURRENT question: {q}

Output ONLY a JSON object: {{"tables": ["t1", ...], "columns": ["table.col", ...]}}. \
Pick the exact table/column names the CURRENT question refers to."""


def parse_link(txt):
    m = re.search(r'\{.*\}', txt, re.S)
    if not m:
        return set(), set()
    try:
        o = json.loads(m.group(0))
    except Exception:
        return set(), set()
    tabs = set(str(t).strip().lower() for t in o.get('tables', []))
    cols = set()
    for c in o.get('columns', []):
        c = str(c).strip().lower()
        cols.add(c.split('.')[-1])                                # bare column name
        if '.' in c:
            tabs.add(c.split('.')[0])
    return tabs, cols


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=40)
    ap.add_argument('--model', default='deepseek-v4-pro')
    ap.add_argument('--api_key', default=os.environ.get('DEEPSEEK_API_KEY', ''))
    ap.add_argument('--base_url', default='https://api.deepseek.com')
    a = ap.parse_args()
    if not a.api_key:
        sys.exit('set DEEPSEEK_API_KEY or pass --api_key')

    SCH = schema_mod.load()
    turns = schema_error_turns()
    print(f'schema-linking error turns available: {len(turns)}; testing {min(a.n, len(turns))}')
    turns = turns[:a.n]

    rec_tab = rec_col = repeat_tab = repeat_col = 0
    both_ok = 0
    for t in turns:
        sch = SCH[t['db_id']]
        msg = [{'role': 'user', 'content': PROMPT.format(
            schema=schema_str(t['db_id'], sch),
            hist='\n'.join(f'  - {h}' for h in t['hist']) or '  (none)',
            q=t['q'])}]
        out = llm.sample(msg, a.model, a.api_key, a.base_url, n=1, temperature=0.0)[0]
        ltab, lcol = parse_link(out)
        gt, gc, pt, pc = t['gt'], t['gc'], t['pt'], t['pc']
        wrong_tabs, wrong_cols = pt - gt, pc - gc         # what pred got WRONG
        miss_tabs, miss_cols = gt - pt, gc - pc           # what gold needs, pred missed
        # recovered = linking supplies the gold table/col the SQL missed
        r_tab = bool(miss_tabs) and miss_tabs.issubset(ltab)
        r_col = bool(miss_cols) and bool(miss_cols & lcol)
        # repeated = linking ALSO picks pred's wrong table/col
        rp_tab = bool(wrong_tabs) and bool(wrong_tabs & ltab)
        rp_col = bool(wrong_cols) and bool(wrong_cols & lcol)
        rec_tab += r_tab; rec_col += r_col; repeat_tab += rp_tab; repeat_col += rp_col
        ok = (r_tab or not miss_tabs) and (r_col or not miss_cols) and not rp_tab
        both_ok += ok
        mark = 'RECOVER' if ok else ('repeat-err' if (rp_tab or rp_col) else 'miss')
        print(f"[{t['id']:>6}] {mark:>10} | link_tab={sorted(ltab)} link_col={sorted(lcol)}")
        print(f"          gold_need_tab={sorted(miss_tabs)} col={sorted(miss_cols)} | pred_wrong_tab={sorted(wrong_tabs)} col={sorted(wrong_cols)}")
        print(f"          Q: {t['q']}")

    n = len(turns)
    print(f"\n=== independent schema-linking on {n} SQL-schema-error turns ===")
    print(f"  recovered gold TABLE pred missed : {rec_tab}/{n} ({100*rec_tab/n:.0f}%)")
    print(f"  recovered gold COLUMN pred missed: {rec_col}/{n} ({100*rec_col/n:.0f}%)")
    print(f"  STILL repeated pred's wrong table: {repeat_tab}/{n} ({100*repeat_tab/n:.0f}%)")
    print(f"  STILL repeated pred's wrong col  : {repeat_col}/{n} ({100*repeat_col/n:.0f}%)")
    print(f"  clean RECOVERY (gold in, wrong-tab out): {both_ok}/{n} ({100*both_ok/n:.0f}%)")
    print("\n=> high recovery + low repeat  => linking carries info the SQL missed (evidence useful)")
    print("=> high repeat                 => linking makes the SAME error (SQL isn't the bottleneck)")


if __name__ == '__main__':
    main()
