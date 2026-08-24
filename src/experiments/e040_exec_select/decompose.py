#!/usr/bin/env python3
"""e040b: size the two remaining levers before spending online/training budget (zero-API).

After exec-grounding capped at 67.00, only two under-tested levers remain:
  (L1) dense external-gold injection (Pi done right) -> raises the POOL (attacks misread at read-time)
  (L2) rich-feature SELECTION over the 175 in-pool-but-mis-selected turns -> captures oracle headroom

This splits P4's wrong turns into SELECTION vs REGEN territory and probes, ZERO-COST:
  - selection territory: can a MULTI-TURN-DELTA rule (feature-D) or an EXEC-SHAPE rule recover the
    correct candidate? (if a deterministic rule already separates them, a learned selector is worth
    building; if not, selection is genuinely dead) -> sizes L2.
  - regen territory: minimal component-distance to gold of the CLOSEST candidate, 1-slot-fixable
    fraction, turn-position distribution -> sizes L1/generation.

Usage: PYTHONPATH=src:. /home/fxy/software/miniconda3/envs/CoE-SQL/bin/python \
          src/experiments/e040_exec_select/decompose.py
"""
import json
import os
import sys
from collections import defaultdict, Counter

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), 'src'))
sys.path.insert(0, os.path.join(os.getcwd(), 'src/experiments/e022_constraint_audit'))

from t2sql import executor
from t2sql.genutil import ex_correct

_saved = sys.argv
sys.argv = ['repair.py']
from repair import repair_join, repair_value, full_support, train_join_support  # noqa
from audit import load_schema  # noqa
sys.argv = _saved

from mtsql.state import sql_state as S

CONFIGS = ['e017_think_qwen', 'e014_iso_reason_qwen', 'e023_ds7b_dev', 'e005_full_qwen',
           'e020_think_iso_retrieval', 'e007_mult_qwen']
_SCH = load_schema('sparc')
_TSUP = train_join_support('sparc', _SCH)
_FSUP = {}


def repair(sql, db):
    if db not in _FSUP:
        _FSUP[db] = full_support(db, _SCH[db], _TSUP)
    dbp = os.path.join('data', 'sparc', 'database', db, db + '.sqlite')
    s1, _, _ = repair_join(sql, _SCH[db], _FSUP[db])
    if s1:
        sql = s1
    s2, _, _ = repair_value(sql, dbp)
    if s2:
        sql = s2
    return sql


def zones(a, b):
    """set of clause families that differ between two SQLs (from audit.gold_diff_zone)."""
    sa, sb = S.extract(a), S.extract(b)
    if not (sa.parsed and sb.parsed):
        return {'unparsed'}
    z = set()
    if set(sa.tables) != set(sb.tables):
        z.add('from_join')
    if [p[2] for p in sa.predicates] != [p[2] for p in sb.predicates] or \
       sorted(p[0] for p in sa.predicates) != sorted(p[0] for p in sb.predicates):
        z.add('where')
    if (sorted(sa.sel_cols), sa.sel_star, sa.agg) != (sorted(sb.sel_cols), sb.sel_star, sb.agg):
        z.add('select')
    if sorted(sa.group_by) != sorted(sb.group_by):
        z.add('group')
    return z


def load(run):
    d = {}
    for l in open(f'src/runs/{run}/traces.jsonl', encoding='utf-8'):
        if l.strip():
            t = json.loads(l)
            d[(str(t['dialog_id']), t['turn_id'])] = t
    return d


def main():
    runs = {c: load(c) for c in CONFIGS}
    keys = sorted(runs[CONFIGS[0]].keys(), key=lambda k: (int(k[0]), k[1]))

    prev_pick = {}   # dialog -> prev submitted (P4) sql
    sel_terr, regen_terr = [], []
    n_correct = 0
    # selection-territory recovery probes
    sel_delta_rec = sel_shape_rec = sel_minedit_rec = 0
    # regen-territory sizing
    regen_mindist = Counter()
    regen_pos = Counter()
    regen_1slot = 0

    for k in keys:
        d = int(k[0])
        t0 = runs[CONFIGS[0]][k]
        db, gold, q = t0['db_id'], t0['gold'], t0['question']
        cand = []
        for c in CONFIGS:
            if k not in runs[c]:
                continue
            rs = repair(runs[c][k]['pred_sql'], db)
            ex = executor.run(rs, db)
            cand.append((c, rs, ex, ex_correct(rs, gold, db)))

        # P4 pick = exec-consensus over non-empty ok (repaired)
        groups = defaultdict(list)
        for i, (c, s, ex, ok) in enumerate(cand):
            if ex.status == 'ok' and ex.n_rows > 0:
                groups[(tuple(sorted(ex.rows)), len(ex.columns))].append(i)
        if groups:
            bs = max(groups, key=lambda g: (len(groups[g]), -min(groups[g])))
            p4i = min(groups[bs])
        else:
            p4i = 0
        p4_sql, p4_ok = cand[p4i][1], cand[p4i][3]
        pool_ok = any(ok for _, _, _, ok in cand)
        prev = prev_pick.get(d)

        if p4_ok:
            n_correct += 1
        elif pool_ok:                     # SELECTION territory
            sel_terr.append(k)
            corr = [i for i, (c, s, ex, ok) in enumerate(cand) if ok]
            # (a) exec-shape rule: is a correct cand the UNIQUE 1x1 among ok when q is scalar?
            ql = q.lower()
            scalar = any(w in ql for w in ['how many', 'number of', 'the average', 'the maximum',
                                           'the minimum', 'the total', 'count of'])
            if scalar:
                shp = [i for i, (c, s, ex, ok) in enumerate(cand)
                       if ex.status == 'ok' and ex.n_rows == 1 and len(ex.columns) == 1]
                if shp and all(i in corr for i in shp[:1]):
                    sel_shape_rec += 1
            # (b) multi-turn delta rule: among cands, the one with MIN zone-diff vs prev submitted
            if prev is not None:
                dists = [(len(zones(s, prev)), i) for i, (c, s, ex, ok) in enumerate(cand)]
                mind = min(dists)[0]
                minset = [i for dd, i in dists if dd == mind]
                if any(i in corr for i in minset):
                    sel_delta_rec += 1
            # (c) plain min-edit-to-any-other (candidate agreement centroid)
            # skip; covered by consensus already
        else:                             # REGEN territory (all wrong)
            regen_terr.append(k)
            dz = min(len(zones(s, gold)) for _, s, _, _ in cand)
            regen_mindist[min(dz, 4)] += 1
            if dz == 1:
                regen_1slot += 1
            regen_pos['first' if t0['turn_id'] == 0 else 'followup'] += 1

        prev_pick[d] = p4_sql

    n = len(keys)
    print(f'turns={n}  P4-correct={n_correct} ({100*n_correct/n:.1f}%)\n')
    ns, nr = len(sel_terr), len(regen_terr)
    print(f'=== SELECTION territory (in-pool, P4 mis-selected): {ns} turns ({100*ns/n:.1f}pp) ===')
    print(f'  a rich-feature selector could in principle recover ALL {ns} -> +{100*ns/n:.1f}pp ceiling')
    print(f'  deterministic-rule recovery (does a simple feature already separate the correct cand?):')
    print(f'    exec-SHAPE rule (scalar->1x1 unique)     : {sel_shape_rec}/{ns} = {100*sel_shape_rec/ns:.0f}%')
    print(f'    multi-turn DELTA rule (min zone-diff/prev): {sel_delta_rec}/{ns} = {100*sel_delta_rec/ns:.0f}%')
    print(f'    (high % = feature-D separates -> learned selector worth building; low % = selection dead)')
    print(f'\n=== REGEN territory (ALL 6 configs wrong): {nr} turns ({100*nr/n:.1f}pp) ===')
    print(f'  closest candidate component-distance to gold (min #clause-zones differing):')
    for dd in sorted(regen_mindist):
        lbl = f'{dd}' + ('+' if dd == 4 else '')
        print(f'    {lbl} zones: {regen_mindist[dd]:4d} ({100*regen_mindist[dd]/nr:.0f}%)')
    print(f'  1-slot-fixable (closest cand differs in exactly 1 zone): {regen_1slot}/{nr} = '
          f'{100*regen_1slot/nr:.0f}%  <- contrastive-repair / state-edit expert target')
    print(f'  turn position: {dict(regen_pos)}')


if __name__ == '__main__':
    main()
