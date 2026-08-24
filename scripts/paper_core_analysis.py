#!/usr/bin/env python3
"""Core paper experiments over the K-candidate trellis (gold-free selection diagnostics).

Sections:
  9.4  projection/cardinality: phi_proj/phi_card corrections vs mis-kills over the self-consistency
       (MBR-Exec) baseline; error-prone phrasings; is projection-continuity multi-turn-only.
  9.5  candidate cluster correctness (denotation & AST clusters): largest-cluster accuracy, minority-
       correct rate, weak-model amplification, when self-consistency works/fails.
  9.6  grounding anti-correlation root cause (phi_ground within-turn AUC + failure decomposition).
  9.7  transition dead-signal post-mortem (coverage / variance / classifier / parse granularity).

All test-suite `correct` flags come from the trellis. No API. Executor results are cached.
Usage: python scripts/paper_core_analysis.py [--trellis PATH]
"""
import argparse, json, os, sys, re
from collections import Counter, defaultdict
from statistics import mean

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from t2sql import executor, state as state_mod, schema as schema_mod, ranking, potentials, evidence, transition

DEFAULT = ('log/sparc/deepseek-v4-pro__seed_42__eot_pf__content_3__db_4__shot_per_db_4__coe/'
           'pipeline_greedy_n150/trellis.json')


def deno_key(ex):
    if ex.status != 'ok':
        return None
    order = sorted(range(len(ex.columns)), key=lambda i: ex.columns[i].lower())
    return frozenset(tuple(r[i] for i in order) for r in ex.rows)


def ast_key(st):
    """Structural (AST) cluster key: FROM tables + predicate sig + agg/group + projection."""
    return (frozenset(st.tables), potentials._pred_sig(st),
            (st.agg, frozenset(st.group)), frozenset(st.sel_cols) | ({'*'} if st.has_star else set()))


def phrasing_bucket(q):
    ql = ' ' + q.lower().strip() + ' '
    if re.search(r'how many|number of|count of|total number', ql): return 'how-many/count'
    if potentials._STAR_CUE.search(ql):                            return 'order/show-all(*cue)'
    if potentials._EACH_CUE.search(ql):                            return 'of-each/every'
    if re.search(r'\bwho\b|whose |which (person|people)', ql):     return 'who/whose'
    if re.search(r'\bname', ql):                                   return 'name(s) of'
    if re.search(r'^ what ', ql):                                  return 'what ...'
    if re.search(r'^ which ', ql):                                 return 'which ...'
    if potentials._REFINE_CUE.search(ql):                          return 'of these/those (refine)'
    return 'other'


def load_turns(trellis):
    """Yield (did, t_idx, turn, cands, prev_selected_state) with per-cand exec/state annotated."""
    SCH = schema_mod.load()
    out = []
    for did, dlg in trellis.items():
        db = dlg['db_id']
        sch = SCH.get(db, {'tables': set(), 'cols': set(), 'col_type': {}})
        turns = dlg['turns']
        for t, turn in enumerate(turns):
            cands = turn['candidates']
            for c in cands:
                c['db_id'] = db
                ex = executor.run(c['sql'], db)
                c['_ex'] = ex
                c['_state'] = state_mod.extract(c['sql'], ex)
                c['_deno'] = deno_key(ex)
            prev_state = None
            if t >= 1 and turns[t - 1]['candidates']:
                pc = turns[t - 1]['candidates'][turns[t - 1].get('selected_idx', 0)]
                pex = executor.run(pc['sql'], db)
                prev_state = state_mod.extract(pc['sql'], pex)
            out.append((did, t, turn, db, sch, cands, prev_state))
    return out


def select_min(cands, energy):
    """Argmin energy, tie-break by generation order (index). energy: id->float."""
    return min(range(len(cands)), key=lambda i: (energy[id(cands[i])], i))


# ============================================================================ 9.5 first (clusters)
def sec_cluster(data):
    print('\n' + '=' * 78)
    print('9.5  CANDIDATE CLUSTER CORRECTNESS  (denotation vs AST clusters)')
    print('=' * 78)
    n_multi = 0; has_corr = 0
    deno_plur_correct = 0; ast_plur_correct = 0
    minority_correct = 0; strict_minority_cluster = 0
    weak_amp = 0; weak_amp_den = 0
    src_wrong = Counter(); src_right = Counter()
    for did, t, turn, db, sch, cands, prev in data:
        if len(cands) < 2:
            continue
        n_multi += 1
        corr = [bool(c['correct']) for c in cands]
        if any(corr):
            has_corr += 1
            if sum(corr) < len(corr) / 2:
                minority_correct += 1
        # denotation clusters
        dgroups = defaultdict(list)
        for i, c in enumerate(cands):
            dgroups[c['_deno']].append(i)          # None (exec-error) is its own bucket
        plur = max(dgroups.values(), key=len)
        plur_correct = any(corr[i] for i in plur)
        if plur_correct: deno_plur_correct += 1
        # is a correct candidate in a strict-minority cluster (smaller than plurality)?
        if any(corr):
            corr_cluster_sizes = [len(g) for k, g in dgroups.items() if any(corr[i] for i in g)]
            if corr_cluster_sizes and max(corr_cluster_sizes) < len(plur):
                strict_minority_cluster += 1
        # AST clusters
        agroups = defaultdict(list)
        for i, c in enumerate(cands):
            agroups[ast_key(c['_state'])].append(i)
        aplur = max(agroups.values(), key=len)
        if any(corr[i] for i in aplur): ast_plur_correct += 1
        # weak-model amplification: does the WRONG plurality cluster over-draw from one source?
        if not plur_correct:
            weak_amp_den += 1
            srcs = Counter(str(cands[i].get('source', '?')).split('+')[0] for i in plur)
            top_src, top_n = srcs.most_common(1)[0]
            if top_n / len(plur) >= 0.6 and len(plur) >= 3:
                weak_amp += 1
        for i, c in enumerate(cands):
            s = str(c.get('source', '?')).split('+')[0]
            (src_right if corr[i] else src_wrong)[s] += 1
    print(f'multi-cand turns: {n_multi}   (with >=1 correct cand: {has_corr})')
    print(f'  largest DENOTATION cluster is correct : {deno_plur_correct}/{n_multi} '
          f'({100*deno_plur_correct/n_multi:.1f}%)  <- MBR-Exec ceiling')
    print(f'  largest AST cluster is correct        : {ast_plur_correct}/{n_multi} '
          f'({100*ast_plur_correct/n_multi:.1f}%)')
    print(f'  correct cand is a MINORITY (<half)    : {minority_correct}/{has_corr} '
          f'({100*minority_correct/max(has_corr,1):.1f}% of solvable turns)')
    print(f'  correct cand only in a SUB-plurality cluster (self-cons cannot reach): '
          f'{strict_minority_cluster}/{has_corr} ({100*strict_minority_cluster/max(has_corr,1):.1f}%)')
    print(f'  wrong plurality cluster dominated (>=60%) by a single source model: '
          f'{weak_amp}/{weak_amp_den} of wrong-cluster turns')
    print('  per-source candidate accuracy (right / total):')
    for s in sorted(set(src_right) | set(src_wrong)):
        tot = src_right[s] + src_wrong[s]
        print(f'    {s:<22} {100*src_right[s]/tot:5.1f}%   (n={tot})')


# ============================================================================ 9.4 projection/card
def sec_projection(data):
    print('\n' + '=' * 78)
    print('9.4  PROJECTION / CARDINALITY  (phi_proj, phi_card, phi_proj_cont over MBR-Exec)')
    print('=' * 78)
    W = 2.0
    def run_selector(extra):
        """extra: fn(turn,cands,prev)-> id->penalty added to self-consistency energy."""
        base_ok = add_ok = 0; corrected = []; miskilled = []
        for did, t, turn, db, sch, cands, prev in data:
            if len(cands) < 2:
                continue
            corr = [bool(c['correct']) for c in cands]
            if not any(corr):
                continue
            sc = ranking.self_consistency_energy(cands)
            b = select_min(cands, sc)
            base_ok += corr[b]
            pen = extra(turn, cands, prev)
            e2 = {id(c): sc[id(c)] + W * pen[id(c)] for c in cands}
            a = select_min(cands, e2)
            add_ok += corr[a]
            if corr[a] and not corr[b]: corrected.append((did, t, turn['utterance']))
            if corr[b] and not corr[a]: miskilled.append((did, t, turn['utterance']))
        return base_ok, add_ok, corrected, miskilled

    def proj_pen(turn, cands, prev):
        return {id(c): potentials.phi_proj(turn['utterance'], c['_state']) for c in cands}
    def card_pen(turn, cands, prev):
        return {id(c): potentials.phi_card(turn['utterance'], c['_ex']) for c in cands}
    def projcard_pen(turn, cands, prev):
        return {id(c): potentials.phi_proj(turn['utterance'], c['_state'])
                       + potentials.phi_card(turn['utterance'], c['_ex']) for c in cands}
    def cont_pen(turn, cands, prev):
        return {id(c): potentials.phi_proj_cont(turn['utterance'], c['_state'], prev) for c in cands}

    solvable = sum(1 for d in data if len(d[5]) >= 2 and any(c['correct'] for c in d[5]))
    print(f'solvable multi-cand turns (a correct cand exists): {solvable}   [energy += {W}*phi]')
    for name, fn in [('phi_proj', proj_pen), ('phi_card', card_pen),
                     ('phi_proj+phi_card', projcard_pen), ('phi_proj_cont', cont_pen)]:
        b, a, corr, mis = fn and run_selector(fn)
        print(f'\n  [{name}]  MBR-Exec top1 = {b}  ->  +{name} = {a}   '
              f'(net {a-b:+d} = corrected {len(corr)} - mis-killed {len(mis)})')
        for tag, lst in [('corrected', corr), ('mis-killed', mis)]:
            print(f'     {tag} ({len(lst)}):')
            for did, t, u in lst[:6]:
                print(f'        d{did} t{t}: {u}')

    # error-prone phrasings: baseline (MBR-Exec) error rate per phrasing bucket
    print('\n  MBR-Exec baseline error rate by question phrasing (solvable turns only):')
    buck_tot = Counter(); buck_err = Counter()
    for did, t, turn, db, sch, cands, prev in data:
        if len(cands) < 2 or not any(c['correct'] for c in cands):
            continue
        sc = ranking.self_consistency_energy(cands)
        b = select_min(cands, sc)
        bk = phrasing_bucket(turn['utterance'])
        buck_tot[bk] += 1
        if not cands[b]['correct']: buck_err[bk] += 1
    for bk in sorted(buck_tot, key=lambda k: -buck_err[k] / buck_tot[k]):
        print(f'    {bk:<22} err {buck_err[bk]:3d}/{buck_tot[bk]:<3d} '
              f'({100*buck_err[bk]/buck_tot[bk]:5.1f}%)')

    # projection continuity: multi-turn only?
    print('\n  phi_proj_cont firing analysis (is it multi-turn-ellipsis-only?):')
    fires_refine = fires_other = 0
    for did, t, turn, db, sch, cands, prev in data:
        if len(cands) < 2:
            continue
        is_refine = bool(potentials._REFINE_CUE.search(' ' + turn['utterance'].lower() + ' '))
        any_fire = any(potentials.phi_proj_cont(turn['utterance'], c['_state'], prev) > 0 for c in cands)
        if any_fire and is_refine: fires_refine += 1
        if any_fire and not is_refine: fires_other += 1
    print(f'    fires on refine turns: {fires_refine}   |  fires on non-refine turns: {fires_other}')
    print('    (by construction phi_proj_cont only fires on _REFINE_CUE + prior state -> multi-turn only)')


# ============================================================================ 9.6 grounding
def sec_grounding(data):
    print('\n' + '=' * 78)
    print('9.6  GROUNDING ANTI-CORRELATION ROOT CAUSE  (phi_ground within-turn AUC + why)')
    print('=' * 78)
    def turn_auc(vals, corr):
        pos = [v for v, c in zip(vals, corr) if not c]; neg = [v for v, c in zip(vals, corr) if c]
        if not pos or not neg: return None
        w = t = 0
        for p in pos:
            for n in neg:
                if p > n: w += 1
                elif p == n: t += 1
        return (w + 0.5 * t) / (len(pos) * len(neg))
    aucs = []; harmful = []
    exp_hist = Counter()
    for did, ti, turn, db, sch, cands, prev in data:
        if len(cands) < 2:
            continue
        corr = [bool(c['correct']) for c in cands]
        vals = [evidence.phi_ground(turn['utterance'], c['_ex']) for c in cands]
        au = turn_auc(vals, corr)
        if au is not None:
            aucs.append(au)
            # a turn where grounding is HARMFUL: it penalizes correct more than wrong
            gc = mean([v for v, c in zip(vals, corr) if c])
            gw = mean([v for v, c in zip(vals, corr) if not c])
            if gc > gw:
                harmful.append((did, ti, turn['utterance'], evidence.expected_answer(turn['utterance'])))
        exp_hist[evidence.expected_answer(turn['utterance'])] += 1
    print(f'phi_ground within-turn AUC (mean over {len(aucs)} turns): {mean(aucs):.3f}  '
          f'(<0.5 = ANTI-correlated: penalizes correct)')
    print(f'question answer-type mix: {dict(exp_hist)}')
    print(f'\n  turns where phi_ground actively HURTS (penalizes correct > wrong): {len(harmful)}')
    hb = Counter(h[3] for h in harmful)
    print(f'    by expected-type of those turns: {dict(hb)}')
    print('    examples (expected-type shown):')
    for did, ti, u, e in harmful[:10]:
        print(f'      [{e}] d{did} t{ti}: {u}')


# ============================================================================ 9.7 transition
def sec_transition(data):
    print('\n' + '=' * 78)
    print('9.7  TRANSITION DEAD-SIGNAL POST-MORTEM  (phi_trans)')
    print('=' * 78)
    n_multi = 0
    move_hist = Counter()
    checkable = 0; has_variance = 0; variance_aligns = 0
    all_same = 0
    prior_scalar = 0
    refine_deno_subset_diff = 0; refine_total = 0
    for did, ti, turn, db, sch, cands, prev in data:
        if len(cands) < 2:
            continue
        n_multi += 1
        move = transition.classify(turn['utterance'])
        move_hist[move] += 1
        corr = [bool(c['correct']) for c in cands]
        pv = [evidence.phi_trans(move, prev, c['_state'], c['sql']) for c in cands]
        any_check = any(transition.invariant(move, prev, c['_state'], c['sql'])[0] for c in cands)
        if any_check:
            checkable += 1
            if len(set(pv)) > 1:
                has_variance += 1
                # does the violation flag align with wrongness? (violators should be wrong)
                viol_wrong = mean([corr[i] for i in range(len(cands)) if pv[i] > 0] or [1])
                nonv_right = mean([corr[i] for i in range(len(cands)) if pv[i] == 0] or [0])
                if nonv_right > viol_wrong:
                    variance_aligns += 1
            else:
                all_same += 1
        # why not checkable: prior scalar/empty?
        if prev is not None and len(prev.focus_rows) <= 1:
            prior_scalar += 1
        # SParC cross-turn diffs: on refine turns, do candidates actually differ in denotation-subset
        # relation to prior, or only in projection?
        if potentials._REFINE_CUE.search(' ' + turn['utterance'].lower() + ' ') and prev is not None:
            refine_total += 1
            denos = set(c['_deno'] for c in cands if c['_deno'] is not None)
            # do any two candidates differ in whether they are a subset of prior?
            subs = set()
            for c in cands:
                if c['_deno'] is not None and prev.focus_rows:
                    subs.add(c['_deno'].issubset(prev.focus_rows))
            if len(subs) > 1:
                refine_deno_subset_diff += 1
    print(f'multi-cand turns: {n_multi}')
    print(f'  heuristic move distribution: {dict(move_hist)}')
    print(f'  turns with a CHECKABLE invariant (coverage): {checkable}/{n_multi} '
          f'({100*checkable/n_multi:.1f}%)')
    print(f'    of checkable: phi_trans has VARIANCE across candidates: {has_variance} '
          f'(all-candidates-identical: {all_same})')
    print(f'    of those with variance: violation aligns with wrongness: {variance_aligns}/{has_variance}')
    print(f'  prior turn was scalar/empty (invariant undefined, needs |prior|>1): {prior_scalar} turns')
    print(f'  refine turns where candidates differ in prior-subset relation (denotation-level '
          f'disagreement exists): {refine_deno_subset_diff}/{refine_total}')
    print('  => if coverage AND variance are both low, the signal is task-absent, not classifier-limited.')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--trellis', default=DEFAULT)
    a = ap.parse_args()
    trellis = json.load(open(a.trellis, encoding='utf-8'))
    print(f'trellis: {a.trellis}\n  dialogs: {len(trellis)}')
    data = load_turns(trellis)
    print(f'  total turns: {len(data)}  |  multi-cand turns: {sum(1 for d in data if len(d[5])>=2)}')
    sec_cluster(data)
    sec_projection(data)
    sec_grounding(data)
    sec_transition(data)


if __name__ == '__main__':
    main()
