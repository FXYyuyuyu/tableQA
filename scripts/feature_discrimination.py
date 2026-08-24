#!/usr/bin/env python3
"""
[NEW] Systematic evidence discovery: extract ~60 features per candidate from 4+1 sources
(Question / Candidate-SQL / Database-execution / History / Consensus) and rank them by their
WITHIN-QUESTION discrimination — pooled pairwise accuracy over (correct, wrong) candidate pairs
inside the same turn (= within-turn AUC). Global classification accuracy is NOT used.

Only CANDIDATE-varying features matter within a turn (pure Question/History features are constant
across a turn's candidates, so they only enter as INTERACTIONS with candidate properties).

Output: each feature's pairwise accuracy + coverage + direction, sorted; keep >=0.55 for the energy.

Usage: python scripts/feature_discrimination.py --trellis log/.../trellis.json
"""
import argparse
import json
import os
import re
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from t2sql import executor, state as state_mod, schema as schema_mod, ranking

NUM = re.compile(r'-?\d+(\.\d+)?$')
def isnum(s): return bool(s) and bool(NUM.match(str(s).strip()))


# ----------------------------------------------------------------- per-candidate features
def cand_features(c, q, prev_state, sch):
    ex = c['_ex']; st = c['_st']; sql = c['sql']; sl = sql.lower()
    ql = ' ' + q.lower() + ' '
    qtok = set(re.findall(r'[a-z]+', ql))
    rows = ex.rows; ncol = len(ex.columns)
    f = {}
    # --- Candidate: SQL structure ---
    f['sql_len_chars'] = len(sql)
    f['sql_len_tok'] = len(sql.split())
    f['n_tables'] = len(st.tables)
    f['n_joins'] = sl.count(' join ')
    f['n_where_preds'] = len(st.predicates)
    f['n_sel_cols'] = 99 if st.has_star else len(set(st.sel_cols))
    f['has_star'] = int(st.has_star)
    f['has_distinct'] = int('distinct' in sl)
    f['has_groupby'] = int(bool(st.group))
    f['n_groupby'] = len(st.group)
    f['has_orderby'] = int('order by' in sl)
    f['has_limit'] = int('limit' in sl)
    f['has_agg'] = int(st.agg is not None)
    f['agg_is_count'] = int(st.agg == 'COUNT')
    f['has_subquery'] = int(sl.count('select') > 1)
    f['has_setop'] = int(any(k in sl for k in (' union ', ' intersect ', ' except ')))
    f['n_str_lit'] = sum(1 for _, _, v in st.predicates if v is not None and not isnum(v))
    f['uses_alias'] = int(bool(re.search(r'\bas\s+t\d|\bt\d\.', sl)))
    # --- Database: execution result shape ---
    f['exec_error'] = int(ex.status != 'ok')
    f['res_rows'] = ex.n_rows
    f['res_cols'] = ncol
    f['res_empty'] = int(ex.status == 'ok' and ex.n_rows == 0)
    f['res_scalar'] = int(ncol == 1 and ex.n_rows == 1)
    f['res_col_allnum'] = int(bool(rows) and ncol == 1 and all(isnum(r[0]) for r in rows[:20] if r and r[0] != ''))
    # --- Database: schema validity ---
    refs = set(st.sel_cols) | {p[0] for p in st.predicates}
    f['n_bad_cols'] = len({x for x in refs if x} - sch.get('cols', set()))
    f['n_bad_tables'] = len(st.tables - sch.get('tables', set()))
    f['agg_group_bad'] = int(st.agg is not None and any(c not in set(st.group) for c in st.sel_bare))
    # --- Interaction: Question x Candidate ---
    q_count = bool(re.search(r'how many|number of|count of|total number', ql))
    q_num = bool(re.search(r'average|\bmean\b|\bmax\b|\bmin\b|maximum|minimum|how much|highest|lowest|most|least', ql))
    q_name = bool(re.search(r'\bnames?\b|\bwho\b|what is the name|which (person|people|name|one)', ql))
    q_each = bool(re.search(r'\beach\b|\bevery\b|for all', ql))
    q_star = bool(re.search(r'order (the|these|those|them)|show all|all information|list all', ql))
    f['q_count_x_scalar'] = int(q_count and not (ncol == 1 and ex.n_rows == 1))          # penalty
    f['q_num_x_scalar'] = int(q_num and not (ncol == 1 and ex.n_rows == 1))
    f['q_name_x_notext'] = int(q_name and f['res_col_allnum'])
    f['q_each_x_multirow'] = int(q_each and not st.has_star and len(set(st.sel_cols)) > 1)  # phi_proj-each
    f['q_each_x_singlerow'] = int(q_each and ex.status == 'ok' and ex.n_rows <= 1)
    f['q_star_x_notstar'] = int(q_star and not st.has_star)                                # phi_proj-star
    # value/column alignment to the question
    lits = [str(v) for _, _, v in st.predicates if v is not None and not isnum(v)]
    f['val_unaligned'] = sum(1 for l in lits if l.lower().strip() not in ql)               # penalty
    tk = lambda cn: set(re.findall(r'[a-z]+', re.sub(r'([A-Z])', r' \1', cn).lower()))
    cols = set(st.sel_cols) | {p[0] for p in st.predicates}
    f['col_unaligned'] = sum(1 for cn in cols if cn and not (tk(cn) & qtok))               # penalty
    # --- Interaction: History x Candidate ---
    if prev_state is not None:
        pp = {(cc, o, str(v).strip().lower()) for cc, o, v in prev_state.predicates if v is not None}
        cp = {(cc, o, str(v).strip().lower()) for cc, o, v in st.predicates if v is not None}
        f['pred_dropped'] = (len(pp - cp) / len(pp)) if pp else 0.0                         # penalty
        f['table_discont'] = int(bool(prev_state.tables) and bool(st.tables) and not (st.tables & prev_state.tables))
        f['proj_discont'] = int(st.has_star != prev_state.has_star)
        f['same_from_prev'] = int(st.tables == prev_state.tables)
        pr = prev_state.focus_rows
        f['res_not_subset_prev'] = int(len(pr) > 0 and st.n_rows > 0 and not st.focus_rows.issubset(pr))
        f['res_size_ratio_prev'] = (st.n_rows / len(pr)) if pr else 1.0
    else:
        for k in ['pred_dropped', 'table_discont', 'proj_discont', 'same_from_prev',
                  'res_not_subset_prev', 'res_size_ratio_prev']:
            f[k] = 0.0
    return f


# ----------------------------------------------------------------- consensus features (need all cands)
def consensus_features(cands):
    def denot(c):
        ex = c['_ex']
        return None if ex.status != 'ok' else ranking.denotation_key(ex)
    dk = [denot(c) for c in cands]
    dcount = Counter(k for k in dk if k is not None)
    strk = [' '.join(c['sql'].split()) for c in cands]
    scount = Counter(strk)
    fromk = [frozenset(c['_st'].tables) for c in cands]
    fcount = Counter(fromk)
    projk = [frozenset(c['_st'].sel_cols) | ({'*'} if c['_st'].has_star else set()) for c in cands]
    pcount = Counter(projk)
    out = []
    for i, c in enumerate(cands):
        out.append({
            'consensus_denot': dcount[dk[i]] if dk[i] is not None else 0,
            'consensus_string': scount[strk[i]],
            'consensus_from': fcount[fromk[i]],
            'consensus_proj': pcount[projk[i]],
            'gen_order': i,
            'is_base': int(i == 0),
        })
    return out


# ----------------------------------------------------------------- within-turn pairwise accuracy
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--trellis', required=True)
    a = ap.parse_args()
    trellis = json.load(open(a.trellis, encoding='utf-8'))
    SCH = schema_mod.load()

    # per feature: [n_pairs, n_correct_ordered]  (both directions tracked)
    hi = defaultdict(lambda: [0, 0.0])   # assume higher=correct
    n_turns = n_pairs = 0

    for did, dlg in trellis.items():
        db = dlg['db_id']; sch = SCH.get(db, {'tables': set(), 'cols': set(), 'col_type': {}, 'by_tab': {}})
        turns = dlg['turns']
        for t, turn in enumerate(turns):
            cs = turn['candidates']
            if len(cs) < 2:
                continue
            prev = None
            if t >= 1 and turns[t - 1]['candidates']:
                pc = turns[t - 1]['candidates'][turns[t - 1]['selected_idx']]
                prev = state_mod.extract(pc['sql'], executor.run(pc['sql'], db))
            for c in cs:
                c['_ex'] = executor.run(c['sql'], db)
                c['_st'] = state_mod.extract(c['sql'], c['_ex'])
            feats = [cand_features(c, turn['utterance'], prev, sch) for c in cs]
            cons = consensus_features(cs)
            for i in range(len(cs)):
                feats[i].update(cons[i])
            corr = [bool(c['correct']) for c in cs]
            if not (any(corr) and not all(corr)):        # need both a correct and a wrong candidate
                continue
            n_turns += 1
            pos = [i for i in range(len(cs)) if corr[i]]
            neg = [i for i in range(len(cs)) if not corr[i]]
            for pi in pos:
                for ni in neg:
                    n_pairs += 1
                    for k in feats[pi]:
                        vp, vn = feats[pi][k], feats[ni].get(k, 0)
                        hi[k][0] += 1
                        if vp > vn: hi[k][1] += 1
                        elif vp == vn: hi[k][1] += 0.5

    print(f'turns with both correct&wrong: {n_turns}   pairwise (correct,wrong) pairs: {n_pairs}\n')
    print('WITHIN-TURN pairwise accuracy (|acc-0.5| = discrimination; dir=which value marks correct):')
    print(f'  {"feature":<22}{"acc":>7}{"dir":>6}   power')
    rows = []
    for k, (n, s) in hi.items():
        acc = s / n if n else 0.5
        rows.append((k, acc, max(acc, 1 - acc)))
    for k, acc, power in sorted(rows, key=lambda x: -x[2]):
        d = 'higher' if acc >= 0.5 else 'lower'
        bar = '#' * int((power - 0.5) * 120)
        tag = ' <== USE' if power >= 0.55 else (' weak' if power >= 0.52 else '')
        print(f'  {k:<22}{acc:6.3f}{d:>7}   {bar}{tag}')


if __name__ == '__main__':
    main()
