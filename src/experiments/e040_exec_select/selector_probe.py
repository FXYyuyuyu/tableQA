#!/usr/bin/env python3
"""e040c: is the multi-turn DELTA feature DEPLOYABLE (not just oracle-recall)? (zero-API)

decompose.py showed the min-zone-diff-vs-prev rule oracle-recovers 42% of the 174 selection-territory
turns. But that's recall on a hand-picked set. Here we measure the NET effect of DELTA-aware policies
on ALL 1203 turns vs P4 (67.00): gain on mis-selected turns MINUS breakage on the 806 already-correct.
If even a naive deployable delta policy nets positive, a learned selector on feature-D is de-risked.

Policies (all gold-free, deployable):
  P4   consensus over ok∧non-empty, tie -> config priority         (baseline 67.00)
  P8b  consensus PRIMARY, tie -> MIN zone-diff vs prev submitted    (delta as tiebreak, conservative)
  P8c  when NO majority (all result-groups size 1), pick MIN zone-diff vs prev; else P4  (delta override on low-confidence)
  P8d  P8c + op-consistency guard: only override toward a candidate whose delta direction matches the
       dialog op cue (also/only->tighten, instead/what about->replace); else keep P4

Reports net QM-TS and, for each policy, the win/loss on the turns it CHANGES from P4.

Usage: PYTHONPATH=src:. /home/fxy/software/miniconda3/envs/CoE-SQL/bin/python \
          src/experiments/e040_exec_select/selector_probe.py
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


def zdiff(a, b):
    sa, sb = S.extract(a), S.extract(b)
    if not (sa.parsed and sb.parsed):
        return 9
    z = 0
    z += set(sa.tables) != set(sb.tables)
    z += ([p[2] for p in sa.predicates] != [p[2] for p in sb.predicates] or
          sorted(p[0] for p in sa.predicates) != sorted(p[0] for p in sb.predicates))
    z += (sorted(sa.sel_cols), sa.sel_star, sa.agg) != (sorted(sb.sel_cols), sb.sel_star, sb.agg)
    z += sorted(sa.group_by) != sorted(sb.group_by)
    return z


def op_tighten(q):
    ql = q.lower()
    if any(w in ql for w in [' also', ' only ', 'furthermore', ' and ', 'as well']):
        return 'tighten'
    if any(w in ql for w in ['instead', 'what about', 'how about', 'rather']):
        return 'replace'
    return None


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

    prev = {}          # dialog -> prev P4-submitted sql (the deployable baseline history)
    tally = defaultdict(int)
    change = defaultdict(lambda: [0, 0])   # policy -> [wins, losses] on turns it differs from P4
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
            cand.append([c, rs, ex, ex_correct(rs, gold, db)])

        okne = [i for i, (c, s, ex, ok) in enumerate(cand) if ex.status == 'ok' and ex.n_rows > 0]
        # consensus groups over ok∧non-empty
        groups = defaultdict(list)
        for i in okne:
            ex = cand[i][2]
            groups[(tuple(sorted(ex.rows)), len(ex.columns))].append(i)
        # vote count per candidate index
        votes = {}
        for g, idxs in groups.items():
            for i in idxs:
                votes[i] = len(idxs)

        pv = prev.get(d)
        pool = okne if okne else list(range(len(cand)))

        # P4: max vote, tie -> priority (min index)
        def p4_pick():
            if groups:
                bs = max(groups, key=lambda g: (len(groups[g]), -min(groups[g])))
                return min(groups[bs])
            return 0
        i4 = p4_pick()

        # P8b: max vote primary, tie -> min zdiff vs prev (follow-up), then priority
        def p8b():
            if not groups:
                return 0
            if pv is None:
                return i4
            best = max(len(v) for v in groups.values())
            cands = [i for g, v in groups.items() if len(v) == best for i in v]
            return min(cands, key=lambda i: (zdiff(cand[i][1], pv), i))
        i8b = p8b()

        # P8c: if no majority (all groups size<=1), pick min-zdiff-vs-prev among pool; else P4
        def p8c():
            if pv is None or not okne:
                return i4
            maxv = max((len(v) for v in groups.values()), default=0)
            if maxv <= 1:
                return min(okne, key=lambda i: (zdiff(cand[i][1], pv), i))
            return i4
        i8c = p8c()

        # P8d: P8c but only override if the winning cand's delta matches op cue
        def p8d():
            if i8c == i4:
                return i4
            op = op_tighten(q)
            zi = zdiff(cand[i8c][1], pv) if pv is not None else 9
            # tighten -> small local edit expected (<=2 zones); replace -> allow more
            if op == 'tighten' and zi <= 2:
                return i8c
            if op == 'replace':
                return i8c
            if op is None and zi <= 1:      # unmarked follow-up: only very local overrides
                return i8c
            return i4
        i8d = p8d()

        ok4 = cand[i4][3]
        for name, i in [('P4', i4), ('P8b', i8b), ('P8c', i8c), ('P8d', i8d)]:
            tally[name] += cand[i][3]
            if name != 'P4' and i != i4:
                if cand[i][3] and not ok4:
                    change[name][0] += 1          # win: fixed a P4 error
                elif not cand[i][3] and ok4:
                    change[name][1] += 1          # loss: broke a P4-correct turn
        prev[d] = cand[i4][1]   # history uses P4 (stable baseline) so all policies compared fairly

    print(f'turns={n}\n=== deployable DELTA-aware policies, net QM-TS vs P4 (67.00 baseline) ===')
    base = tally['P4'] / n
    for name in ['P4', 'P8b', 'P8c', 'P8d']:
        v = tally[name] / n
        w, l = change[name]
        wl = f'  overrides: +{w} fixed / -{l} broke (net {w - l:+d})' if name != 'P4' else ''
        print(f'  {name:5s} {100*v:.2f}   (Δ vs P4 {100*(v-base):+.2f}){wl}')


if __name__ == '__main__':
    main()
