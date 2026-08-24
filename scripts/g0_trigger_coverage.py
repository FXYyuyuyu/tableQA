#!/usr/bin/env python3
"""G0: PRE-GENERATION ambiguity-trigger coverage matrix (FCR gate experiment. Zero API).

Triggers may look ONLY at information available BEFORE generating SQL for the turn:
the current question text, the schema, and the dialogue position (turn index / prior utterances).
Never the prediction, never gold.

Triggers:
  A1 multi-table anchor : >=2 distinct tables lexically anchored by question content words
                          (the "abbreviations -> airlines vs airports" interpretation fork).
  A2 sibling column     : a content word matches same-named columns in >=2 tables (and no table).
  B  table/column clash : a content word matches BOTH a table name AND a column in a DIFFERENT
                          table (the flights.Airline -> airlines trap).
  C  backref/ellipsis   : turn>0 AND (backref cue OR very short elliptical question).
  P  projection cue     : order/show-all/each-every convention cues (phi_proj territory).

Measured per dataset (sparc/cosql) against the v2 error_type_analysis.json:
  - coverage (recall) on HARD linking turns (schema_table/schema_col), per category & per flag
    (inherited subset vs C, fk_link subset vs B) -- mechanism alignment;
  - coverage of projection_only turns by P;
  - false-fire rate on CLEAN turns (not EX-fail) -- the fork-cost side of the gate.
GATE: union(A1,A2,B,C) hard-coverage >= 60%  AND  clean-turn union fire rate <= 30%.

Usage: python scripts/g0_trigger_coverage.py
"""
import json
import os
import re
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from t2sql.potentials import _STAR_CUE, _EACH_CUE

RUN = 'deepseek-v4-pro__seed_42__eot_pf__content_3__db_4__shot_per_db_4__coe'

STOP = set('''a an the of in on at to for from by with and or is are was were be been do does did
what which who whose whom how many much all any there their they them these those this that it its
he she his her you your we our i me my please can could tell give show me find out list than then
also too as well about ones one out has have had not no more most least'''.split())
GENERIC = {'id', 'ids', 'name', 'names', 'number', 'numbers', 'count', 'total', 'value', 'values'}

BACKREF = re.compile(r'\b(these|those|them|the above|the ones?|of (that|it)|among (them|these|those)|'
                     r'which one|that one|the same|the (first|second|last) one|his|her|its|theirs?)\b')


def name_variants(name):
    """lowercased variants of a schema identifier: joined, underscore-split parts, de-pluralized."""
    n = name.lower()
    parts = [p for p in re.split(r'[_\s]+', n) if p]
    out = {n, n.replace('_', ''), ' '.join(parts)}
    out.update(parts)
    out |= {v[:-1] for v in list(out) if v.endswith('s') and len(v) > 3}
    return out


def build_schema(tables_path):
    with open(tables_path, encoding='utf-8') as f:
        dbs = json.load(f)
    S = {}
    for db in dbs:
        tabs = [t.lower() for t in db['table_names_original']]
        cols = db['column_names_original']
        tab_vars = {t: name_variants(t) for t in tabs}
        col_tabs = {}                                     # col variant -> set(tables containing it)
        for (ti, cname) in cols:
            if ti < 0:
                continue
            for v in name_variants(cname):
                col_tabs.setdefault(v, set()).add(tabs[ti])
        S[db['db_id']] = {'tabs': tabs, 'tab_vars': tab_vars, 'col_tabs': col_tabs}
    return S


def content_tokens(q):
    toks = re.findall(r'[a-z][a-z0-9_]*', q.lower())
    out = []
    for t in toks:
        if t in STOP or len(t) < 3:
            continue
        out.append(t[:-1] if (t.endswith('s') and len(t) > 3) else t)
    return set(out)


def fire_triggers(q, turn_idx, sch):
    ql = ' ' + q.lower() + ' '
    toks = content_tokens(q)
    tab_hits = {t for t in sch['tabs'] if toks & sch['tab_vars'][t]}
    a1 = len(tab_hits) >= 2
    a2 = b = False
    for tk in toks:
        if tk in GENERIC:
            continue
        owner_tabs = sch['col_tabs'].get(tk, set())
        hits_tab = any(tk in sch['tab_vars'][t] for t in sch['tabs'])
        if not hits_tab and len(owner_tabs) >= 2:
            a2 = True
        if hits_tab:
            self_tabs = {t for t in sch['tabs'] if tk in sch['tab_vars'][t]}
            if owner_tabs - self_tabs:                    # same word is a COLUMN elsewhere
                b = True
    c = turn_idx > 0 and (bool(BACKREF.search(ql)) or len(re.findall(r'\w+', q)) <= 5)
    p = bool(_STAR_CUE.search(ql) or _EACH_CUE.search(ql))
    return {'A1': a1, 'A2': a2, 'B': b, 'C': c, 'P': p}


def run_dataset(ds):
    log_dir = os.path.join('log', ds, RUN)
    sch = build_schema(os.path.join('data', ds, 'tables.json'))
    dev = json.load(open(os.path.join('data', ds, 'dev.json'), encoding='utf-8'))
    per_sample = json.load(open(os.path.join(log_dir, 'error_type_analysis.json'),
                                encoding='utf-8'))['per_sample']
    errors = json.load(open(os.path.join(log_dir, 'errors.json'), encoding='utf-8'))
    exfail = {(e['dialog_id'], e['turn_id']) for e in errors if e.get('ex_fail')}
    cls = {(s['dialog_id'], s['turn_id']): s for s in per_sample}

    fires = {}                                            # (i,j) -> trigger dict
    for i, ex in enumerate(dev):
        db = sch[ex['database_id']]
        for j, turn in enumerate(ex['interaction']):
            fires[(i, j)] = fire_triggers(turn['utterance'], j, db)

    TRIG = ['A1', 'A2', 'B', 'C', 'P']
    hard = [k for k, s in cls.items() if s['cat'] in ('schema_table', 'schema_col')]
    proj = [k for k, s in cls.items() if s['cat'] == 'projection_only']
    clean = [k for k in fires if k not in exfail]

    def rate(keys, trig=None, union=None):
        if not keys:
            return 0, 0
        if union:
            n = sum(1 for k in keys if any(fires[k][t] for t in union))
        else:
            n = sum(1 for k in keys if fires[k][trig])
        return n, len(keys)

    print(f'\n{"="*74}\n{ds.upper()}  turns={len(fires)}  hard={len(hard)}  '
          f'projection_only={len(proj)}  clean={len(clean)}\n{"="*74}')
    print(f'  {"trigger":<10}{"hard-cov":>12}{"proj-cov":>12}{"clean-fire":>12}')
    for t in TRIG:
        h, hn = rate(hard, t); p, pn = rate(proj, t); c, cn = rate(clean, t)
        print(f'  {t:<10}{h:>6}/{hn:<3}{100*h/hn:5.0f}%{p:>5}/{pn:<3}{100*p/max(pn,1):4.0f}%'
              f'{c:>6}/{cn:<4}{100*c/cn:4.0f}%')
    for name, u in [('A1+A2+B+C', ['A1', 'A2', 'B', 'C']),
                    ('  +P (all)', ['A1', 'A2', 'B', 'C', 'P'])]:
        h, hn = rate(hard, union=u); p, pn = rate(proj, union=u); c, cn = rate(clean, union=u)
        print(f'  {name:<10}{h:>6}/{hn:<3}{100*h/hn:5.0f}%{p:>5}/{pn:<3}{100*p/max(pn,1):4.0f}%'
              f'{c:>6}/{cn:<4}{100*c/cn:4.0f}%')

    # mechanism alignment: does the RIGHT trigger cover the RIGHT flagged subset?
    inh = [k for k in hard if cls[k]['inherited']]
    fk = [k for k in hard if cls[k].get('fk_link')]
    sib = [k for k in hard if cls[k].get('sibling')]
    ci, ni = rate(inh, 'C'); bf, nf = rate(fk, 'B'); a2s, ns = rate(sib, 'A2')
    print(f'\n  alignment: C on inherited-subset {ci}/{ni} ({100*ci/max(ni,1):.0f}%)   '
          f'B on fk_link-subset {bf}/{nf} ({100*bf/max(nf,1):.0f}%)   '
          f'A2 on sibling-subset {a2s}/{ns} ({100*a2s/max(ns,1):.0f}%)')
    h, hn = rate(hard, union=['A1', 'A2', 'B', 'C'])
    c, cn = rate(clean, union=['A1', 'A2', 'B', 'C'])
    ok = (h / hn >= 0.60) and (c / cn <= 0.30)
    print(f'\n  GATE (union hard-cov>=60% & clean-fire<=30%): '
          f'{100*h/hn:.0f}% / {100*c/cn:.0f}%  -> {"PASS" if ok else "FAIL"}')

    out = {k_str(k): v for k, v in fires.items()}
    with open(os.path.join(log_dir, 'g0_triggers.json'), 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False)
    return fires, cls, hard, clean


def k_str(k):
    return f'{k[0]}-{k[1]}'


if __name__ == '__main__':
    for ds in ['sparc', 'cosql']:
        run_dataset(ds)
