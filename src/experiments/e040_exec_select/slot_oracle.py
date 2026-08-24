#!/usr/bin/env python3
"""e040d: the SLOT-LEVEL oracle — the real ceiling of L1b (contrastive/compositional 1-slot repair).

L1b assembles a correct SQL by fixing individual slots. Its ceiling is NOT the whole-SQL oracle
(80.96) but the SLOT-LEVEL oracle: if, for each clause-zone (tables/select/where/group), SOME
candidate matches gold on that zone, the turn is in principle assemblable. If different configs get
DIFFERENT zones right, slot-oracle >> whole-oracle -> big L1b headroom. If zones are correlated
(configs right/wrong on whole SQLs together), slot-oracle ≈ whole-oracle -> L1b capped.

Also reports, on the REGEN territory (all 6 whole-SQL-wrong), how many are slot-assemblable, and the
per-zone "which zone is the bottleneck" breakdown -> tells L1b which slot to target.

GOLD used only to define the oracle ceiling (measurement), as always.

Usage: PYTHONPATH=src:. /home/fxy/software/miniconda3/envs/CoE-SQL/bin/python \
          src/experiments/e040_exec_select/slot_oracle.py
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


def zone_vals(sql):
    """(tables, select, where, group) canonical zone values for equality vs gold."""
    s = S.extract(sql)
    if not s.parsed:
        return None
    return (
        frozenset(s.tables),
        (tuple(sorted(s.sel_cols)), s.sel_star, s.agg),
        frozenset(p[0] for p in s.predicates) | frozenset(p[2] for p in s.predicates),
        frozenset(s.group_by),
    )


ZONES = ['tables', 'select', 'where', 'group']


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
    n = len(keys)

    whole_oracle = slot_oracle = 0
    regen = 0                       # all-6-whole-wrong
    regen_slot_assemblable = 0
    bottleneck = Counter()          # among regen, which single zone is the ONLY unmatched one
    zone_matchable = Counter()      # per zone, fraction of turns where some cand matches gold
    for k in keys:
        t0 = runs[CONFIGS[0]][k]
        db, gold = t0['db_id'], t0['gold']
        gz = zone_vals(gold)
        cands = []
        wholes = []
        for c in CONFIGS:
            if k not in runs[c]:
                continue
            rs = repair(runs[c][k]['pred_sql'], db)
            cands.append(zone_vals(rs))
            wholes.append(ex_correct(rs, gold, db))
        if gz is None:
            continue
        whole_ok = any(wholes)
        whole_oracle += whole_ok
        # per-zone matchability
        zmatch = {}
        for zi, z in enumerate(ZONES):
            m = any(cz is not None and cz[zi] == gz[zi] for cz in cands)
            zmatch[z] = m
            zone_matchable[z] += m
        assemblable = all(zmatch.values())
        slot_oracle += assemblable
        if not whole_ok:
            regen += 1
            if assemblable:
                regen_slot_assemblable += 1
            unmatched = [z for z in ZONES if not zmatch[z]]
            if len(unmatched) == 1:
                bottleneck[unmatched[0]] += 1
            elif len(unmatched) == 0:
                bottleneck['none(assemblable)'] += 1
            else:
                bottleneck[f'{len(unmatched)}-zones'] += 1

    print(f'turns={n}\n')
    print(f'whole-SQL oracle (some cand fully correct) : {100*whole_oracle/n:.2f}')
    print(f'SLOT-LEVEL oracle (each zone matched by some cand): {100*slot_oracle/n:.2f}  '
          f'(+{100*(slot_oracle-whole_oracle)/n:.2f} over whole)')
    print(f'\nper-zone matchability (some cand matches gold on this zone):')
    for z in ZONES:
        print(f'  {z:8s}: {100*zone_matchable[z]/n:.1f}%')
    print(f'\n=== REGEN territory (all 6 whole-wrong): {regen} turns ===')
    print(f'  slot-assemblable (all zones matchable despite no whole-correct): '
          f'{regen_slot_assemblable}/{regen} = {100*regen_slot_assemblable/regen:.0f}%')
    print(f'    -> these are pure ASSEMBLY wins (right slots exist, scattered across configs) = L1b target')
    print(f'  bottleneck zone (the ONE unmatched zone) among regen:')
    for z, c in bottleneck.most_common():
        print(f'    {z:18s}: {c:4d} ({100*c/regen:.0f}%)')


if __name__ == '__main__':
    main()
