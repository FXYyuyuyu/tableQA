#!/usr/bin/env python3
"""Pool-quality diagnostics for a run's trellis: per-generator accuracy, per-turn correct/wrong
noise ratio, Oracle@K ceiling, and candidate diversity (string / AST / denotation duplicates).
Read-only over the trellis; denotation clustering uses the LOCAL sqlite executor (no API)."""
import argparse, json, os, sys, re
from collections import Counter, defaultdict
from statistics import mean, median

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from t2sql import executor, state as state_mod, potentials

DEFAULT = ('log/sparc/deepseek-v4-pro__seed_42__eot_pf__content_3__db_4__shot_per_db_4__coe/'
           'pipeline_edit-rewrite-scratch-cot_b2_n60/trellis.json')


def norm_sql(s):
    return re.sub(r'\s+', ' ', (s or '').strip().lower().replace('"', "'")).rstrip(';')


def deno_key(ex):
    if ex.status != 'ok':
        return None
    order = sorted(range(len(ex.columns)), key=lambda i: ex.columns[i].lower())
    return frozenset(tuple(r[i] for i in order) for r in ex.rows)


def ast_key(st):
    return (frozenset(st.tables), potentials._pred_sig(st), (st.agg, frozenset(st.group)),
            frozenset(st.sel_cols) | ({'*'} if st.has_star else set()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--trellis', default=DEFAULT)
    a = ap.parse_args()
    tr = json.load(open(a.trellis, encoding='utf-8'))
    print(f'trellis: {a.trellis}\n  dialogs: {len(tr)}')

    src_ok = Counter(); src_tot = Counter()
    base_src_ok = Counter(); base_src_tot = Counter()      # generators only (strip +snap)
    n_turns = 0
    correct_frac = []            # per-turn fraction of candidates that are correct
    turn_ncand = []
    oracle_hit = 0               # turn has >=1 correct candidate
    zero_correct = 0             # turn has 0 correct (unsolvable at selection time)
    all_correct = 0             # all candidates correct (no noise)
    # diversity
    dup_string = []             # per-turn: distinct normalized SQL / n_cand
    dup_ast = []
    dup_deno = []
    correct_deno_minority = 0    # correct denotation cluster is NOT the largest
    for did, dlg in tr.items():
        db = dlg['db_id']
        for turn in dlg['turns']:
            cands = turn['candidates']
            if not cands:
                continue
            n_turns += 1
            n = len(cands)
            turn_ncand.append(n)
            corr = [bool(c['correct']) for c in cands]
            nc = sum(corr)
            correct_frac.append(nc / n)
            if nc >= 1: oracle_hit += 1
            if nc == 0: zero_correct += 1
            if nc == n: all_correct += 1
            for c, ok in zip(cands, corr):
                s = c.get('source', '?')
                src_ok[s] += ok; src_tot[s] += 1
                bs = s.split('+')[0]
                base_src_ok[bs] += ok; base_src_tot[bs] += 1
            # diversity
            strs = [norm_sql(c['sql']) for c in cands]
            dup_string.append(len(set(strs)) / n)
            asts = []; denos = []; deno_correct = defaultdict(bool); deno_size = Counter()
            for c, ok in zip(cands, corr):
                ex = executor.run(c['sql'], db); st = state_mod.extract(c['sql'], ex)
                ak = ast_key(st); dk = deno_key(ex)
                asts.append(ak); denos.append(dk)
                deno_size[dk] += 1
                if ok: deno_correct[dk] = True
            dup_ast.append(len(set(asts)) / n)
            dup_deno.append(len(set(x for x in denos if x is not None)) / n if any(x is not None for x in denos) else 0)
            if nc >= 1:
                largest = max(deno_size.values())
                corr_cluster_max = max((deno_size[k] for k, v in deno_correct.items() if v), default=0)
                if corr_cluster_max < largest:
                    correct_deno_minority += 1

    print(f'  turns: {n_turns}   mean candidates/turn: {mean(turn_ncand):.1f} '
          f'(median {int(median(turn_ncand))}, min {min(turn_ncand)}, max {max(turn_ncand)})')

    print('\n=== per-GENERATOR candidate accuracy (base source, +snap merged) ===')
    for s in sorted(base_src_tot, key=lambda s: -base_src_ok[s]/max(base_src_tot[s],1)):
        print(f'  {s:<26} {100*base_src_ok[s]/base_src_tot[s]:5.1f}%   ({base_src_ok[s]}/{base_src_tot[s]})')
    print('  --- including +snap variants separately ---')
    for s in sorted(src_tot, key=lambda s: -src_ok[s]/max(src_tot[s],1)):
        if '+snap' in s or 'fallback' in s:
            print(f'  {s:<26} {100*src_ok[s]/max(src_tot[s],1):5.1f}%   ({src_ok[s]}/{src_tot[s]})')

    print('\n=== per-turn correct/wrong noise ===')
    print(f'  mean correct fraction/turn: {100*mean(correct_frac):.1f}%   '
          f'(median {100*median(correct_frac):.1f}%)')
    print(f'  turns with 0 correct (unsolvable at selection): {zero_correct}/{n_turns} '
          f'({100*zero_correct/n_turns:.1f}%)')
    print(f'  turns ALL-correct (no noise):                   {all_correct}/{n_turns} '
          f'({100*all_correct/n_turns:.1f}%)')
    # noise buckets
    b = Counter()
    for f in correct_frac:
        if f == 0: b['0%'] += 1
        elif f < 0.25: b['(0,25%)'] += 1
        elif f < 0.5: b['[25,50%)'] += 1
        elif f < 0.75: b['[50,75%)'] += 1
        elif f < 1: b['[75,100%)'] += 1
        else: b['100%'] += 1
    print('  distribution of per-turn correct-fraction:')
    for k in ['0%','(0,25%)','[25,50%)','[50,75%)','[75,100%)','100%']:
        print(f'    {k:<10} {b[k]:3d} turns ({100*b[k]/n_turns:4.1f}%)')

    print('\n=== Oracle@K (a correct candidate EXISTS in the pool) ===')
    print(f'  Oracle@K = {oracle_hit}/{n_turns} ({100*oracle_hit/n_turns:.1f}%)   '
          f'<- upper bound of ANY selector on this pool')

    print('\n=== diversity / duplication (distinct / n_candidates, lower = more duplicates) ===')
    print(f'  distinct normalized SQL / turn:  {100*mean(dup_string):.1f}%')
    print(f'  distinct AST cluster / turn:     {100*mean(dup_ast):.1f}%')
    print(f'  distinct denotation / turn:      {100*mean(dup_deno):.1f}%')
    print(f'  turns where the correct denotation cluster is a MINORITY (self-cons cannot reach): '
          f'{correct_deno_minority}/{oracle_hit} ({100*correct_deno_minority/max(oracle_hit,1):.1f}% of solvable)')


if __name__ == '__main__':
    main()
