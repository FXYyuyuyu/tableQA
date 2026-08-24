#!/usr/bin/env python3
"""
[NEW] Catalog the information gain of EVERY candidate-scoring evidence on the true-TS trellis.

For each evidence we compute a per-candidate ENERGY (lower = should be more likely CORRECT) and the
within-turn AUC = P(energy_wrong > energy_correct), averaged over turns that have both a correct and
a wrong candidate. AUC>0.5 means the evidence ranks correct candidates better; ~0.5 = no gain.

Usage: python scripts/evidence_audit.py --trellis log/.../trellis_ts.json
"""
import argparse
import json
import os
import re
import sys
from statistics import mean

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from t2sql import executor, state as state_mod, schema as schema_mod, ranking, potentials, evidence


def is_num(s):
    try:
        float(s); return True
    except Exception:
        return False


def q_align(question, st):
    ql = question.lower(); qtok = set(re.findall(r'[a-z]+', ql))
    lits = [str(v) for (c, o, v) in st.predicates if v is not None and not is_num(str(v))]
    val = mean(1.0 if str(l).lower().strip() in ql else 0.0 for l in lits) if lits else 0.5
    cols = set(st.sel_cols) | {c for c, o, v in st.predicates}
    tk = lambda c: set(re.findall(r'[a-z]+', re.sub(r'([A-Z])', r' \1', c).lower()))
    col = mean(1.0 if (tk(c) & qtok) else 0.0 for c in cols if c) if cols else 0.5
    return val, col


def auc(correct_e, wrong_e):
    """P(wrong energy > correct energy). >0.5 = evidence ranks correct below wrong (good)."""
    if not correct_e or not wrong_e:
        return None
    w = t = 0
    for ce in correct_e:
        for we in wrong_e:
            if we > ce: w += 1
            elif we == ce: t += 1
    return (w + 0.5 * t) / (len(correct_e) * len(wrong_e))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--trellis', required=True)
    a = ap.parse_args()
    trellis = json.load(open(a.trellis, encoding='utf-8'))
    SCH = schema_mod.load()

    FEATS = ['selfcons', 'cons_from', 'cons_pred', 'cons_agg', 'cons_proj', 'xmodel',
             'phi_proj', 'phi_proj_cont', 'phi_card', 'phi_type', 'phi_exist', 'phi_domain',
             'phi_agg_group', 'val_align', 'col_align', 'gen_order', 'sql_len', 'n_tables', 'n_selcol']
    acc = {f: [] for f in FEATS}

    for did, dlg in trellis.items():
        db = dlg['db_id']; sch = SCH.get(db, {'tables': set(), 'cols': set(), 'col_type': {}, 'by_tab': {}})
        turns = dlg['turns']
        for t, turn in enumerate(turns):
            cs = turn['candidates']
            if len(cs) < 2 or not (any(c['correct'] for c in cs) and not all(c['correct'] for c in cs)):
                continue
            prev = None
            if t >= 1 and turns[t - 1]['candidates']:
                pc = turns[t - 1]['candidates'][turns[t - 1]['selected_idx']]
                prev = state_mod.extract(pc['sql'], executor.run(pc['sql'], db))
            for c in cs:
                c['db_id'] = db
                c['_ex'] = executor.run(c['sql'], db)
                c['_st'] = c['_state'] = state_mod.extract(c['sql'], c['_ex'])
            sc = ranking.self_consistency_energy(cs)
            xm = ranking.cross_model_energy(cs)
            comp = potentials.component_consensus(cs)
            # energy per feature (lower = should be correct)
            E = {f: {'c': [], 'w': []} for f in FEATS}
            for gi, c in enumerate(cs):
                st = c['_st']; q = turn['utterance']
                va, co = q_align(q, st)
                e = {
                    'selfcons': sc[id(c)], 'cons_from': comp[id(c)]['from'], 'cons_pred': comp[id(c)]['pred'],
                    'cons_agg': comp[id(c)]['agg'], 'cons_proj': comp[id(c)]['proj'], 'xmodel': xm[id(c)],
                    'phi_proj': potentials.phi_proj(q, st), 'phi_proj_cont': potentials.phi_proj_cont(q, st, prev),
                    'phi_card': potentials.phi_card(q, c['_ex']), 'phi_type': potentials.phi_type(q, st, c['_ex'], sch),
                    'phi_exist': potentials.phi_exist(st, sch), 'phi_domain': potentials.phi_domain(st, db, sch),
                    'phi_agg_group': potentials.phi_agg_group(st), 'val_align': -va, 'col_align': -co,
                    'gen_order': gi, 'sql_len': len(c['sql']), 'n_tables': len(st.tables),
                    'n_selcol': (99 if st.has_star else len(set(st.sel_cols))),
                }
                k = 'c' if c['correct'] else 'w'
                for f in FEATS:
                    E[f][k].append(e[f])
            for f in FEATS:
                au = auc(E[f]['c'], E[f]['w'])
                if au is not None:
                    acc[f].append(au)

    print(f'trellis: {len(trellis)} dialogs; turns with both correct&wrong: {len(acc["selfcons"])}\n')
    print('within-turn AUC (>0.5 = evidence ranks CORRECT candidates better):')
    print(f'  {"evidence":<16}{"AUC":>7}   gain')
    for f in sorted(FEATS, key=lambda f: -(mean(acc[f]) if acc[f] else 0.5)):
        if acc[f]:
            m = mean(acc[f])
            bar = '#' * int(max(0, (m - 0.5)) * 100)
            tag = ' <== USE' if m >= 0.55 else (' weak' if m >= 0.52 else '')
            print(f'  {f:<16}{m:7.3f}   {bar}{tag}')


if __name__ == '__main__':
    main()
