#!/usr/bin/env python3
"""e040: EXECUTION-GROUNDED SELECTION ceiling (zero API). The user's chosen lever: execution
grounding is the ONLY class that ever moved pred-H TS (e022/e023 constraint stack +0.91). Prior
SELECTION attempts (G1 arbiters) used LEARNED features and failed (ceiling 71.82). NEVER tested:
DETERMINISTIC selection driven purely by execution evidence (exec-ok / non-empty / result-consensus)
across DIVERSE reasoning configs (think/no-think/iso/other-model — the only real complementarity
source, oracle 74.56 per complementarity-verdict).

Question: does execution-evidence selection beat best-single (66.00-ish) and how close to the
config-oracle? If it clears best-single meaningfully -> real headroom. If not -> execution grounding
for selection is also exhausted, and we report that decisively.

All policies are GOLD-FREE (deployable). ex_correct (test-suite EX) is used only to SCORE, never to
select. Re-execution on main DB gives result signatures for consensus.

Usage: PYTHONPATH=src:. /home/fxy/software/miniconda3/envs/CoE-SQL/bin/python \
          src/experiments/e040_exec_select/measure.py
"""
import json
import os
import re
import sys
from collections import defaultdict, Counter

_SCALAR_RE = re.compile(r'\b(how many|number of|count of|total number|the count|'
                        r'the average|the maximum|the minimum|the total|the sum|'
                        r'average of|maximum of|minimum of|sum of|what is the (average|max|min|sum|total))\b')


def is_scalar_q(question):
    return bool(_SCALAR_RE.search((question or '').lower()))

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), 'src'))

from t2sql import executor
from t2sql.genutil import ex_correct

# reuse e022 deterministic repairs (R1 join-support, R2 value-probe). repair.py runs argparse at
# import time -> guard sys.argv so it takes defaults instead of eating ours.
sys.path.insert(0, os.path.join(os.getcwd(), 'src/experiments/e022_constraint_audit'))
_saved_argv = sys.argv
sys.argv = ['repair.py']
from repair import repair_join, repair_value, full_support, train_join_support  # noqa: E402
from audit import load_schema  # noqa: E402
sys.argv = _saved_argv

_SCH = load_schema('sparc')
_TSUP = train_join_support('sparc', _SCH)
_FSUP = {}


def repair(sql, db):
    """apply R1 (join-support rewrite) then R2 (value snap); return repaired sql (or original)."""
    if db not in _FSUP:
        _FSUP[db] = full_support(db, _SCH[db], _TSUP)
    db_path = os.path.join('data', 'sparc', 'database', db, db + '.sqlite')
    s1, _, _ = repair_join(sql, _SCH[db], _FSUP[db])
    if s1:
        sql = s1
    s2, _, _ = repair_value(sql, db_path)
    if s2:
        sql = s2
    return sql


# diverse config set (full-dev 1203), priority order = tie-break (best base first)
CONFIGS = ['e017_think_qwen', 'e014_iso_reason_qwen', 'e023_ds7b_dev', 'e005_full_qwen',
           'e020_think_iso_retrieval', 'e007_mult_qwen']


def load(run):
    d = {}
    with open(f'src/runs/{run}/traces.jsonl', encoding='utf-8') as f:
        for l in f:
            if not l.strip():
                continue
            t = json.loads(l)
            d[(str(t['dialog_id']), t['turn_id'])] = t
    return d


def sig(sql, db):
    """order-independent execution result signature on main DB; None if error."""
    ex = executor.run(sql or '', db)
    if ex.status != 'ok':
        return None, ex
    return (tuple(sorted(ex.rows)), len(ex.columns)), ex


def main():
    runs = {c: load(c) for c in CONFIGS}
    keys = sorted(runs[CONFIGS[0]].keys(), key=lambda k: (int(k[0]), k[1]))
    print(f'configs={CONFIGS}\nturns={len(keys)}\n')

    # per-config raw TS
    raw = {}
    for c in CONFIGS:
        ok = sum(ex_correct(runs[c][k]['pred_sql'], runs[c][k]['gold'], runs[c][k]['db_id'])
                 for k in keys if k in runs[c])
        raw[c] = ok / len(keys)
    print('=== per-config QM-TS (test-suite EX) ===')
    for c in CONFIGS:
        print(f'  {c:28s} {100*raw[c]:.2f}')
    best_single = max(raw.values())

    # selection policies
    n = len(keys)
    correct = defaultdict(int)
    oracle = 0
    route_counts = Counter()
    p4_pick = {}  # (dialog,turn) -> selected sql, for official eval
    reg = Counter()  # regen-ceiling cross-tab
    for k in keys:
        db = runs[CONFIGS[0]][k]['db_id']
        gold = runs[CONFIGS[0]][k]['gold']
        cand = []  # (config, sql, sig, ex)
        for c in CONFIGS:
            if k not in runs[c]:
                continue
            sql = runs[c][k]['pred_sql']
            s, ex = sig(sql, db)
            cand.append((c, sql, s, ex))

        # oracle: any config correct
        pool_correct = any(ex_correct(sql, gold, db) for c, sql, s, ex in cand)
        if pool_correct:
            oracle += 1

        # helper to score a chosen sql
        def score(sql):
            return ex_correct(sql, gold, db)

        # P0 best-single (fixed e017)
        correct['P0_best_single'] += score(cand[0][1])

        # P1 valid-priority: first in priority order that is ok & non-empty; else first ok; else p0
        pick = None
        for c, sql, s, ex in cand:
            if ex.status == 'ok' and ex.n_rows > 0:
                pick = sql; break
        if pick is None:
            for c, sql, s, ex in cand:
                if ex.status == 'ok':
                    pick = sql; break
        if pick is None:
            pick = cand[0][1]
        correct['P1_valid_priority'] += score(pick)

        # P2 exec-consensus (MBR over non-empty ok results); tie -> priority order
        groups = defaultdict(list)  # sig -> [config indices in priority order]
        for i, (c, sql, s, ex) in enumerate(cand):
            if ex.status == 'ok' and ex.n_rows > 0:
                groups[s].append(i)
        if groups:
            # largest group; tie broken by best-priority member
            best_sig = max(groups, key=lambda s: (len(groups[s]), -min(groups[s])))
            chosen_i = min(groups[best_sig])
            pick2 = cand[chosen_i][1]
            route_counts[cand[chosen_i][0]] += 1
        else:
            pick2 = pick  # fall back to P1
            route_counts['fallback'] += 1
        correct['P2_exec_consensus'] += score(pick2)

        # P3 consensus but include empty-ok results in voting (emptiness allowed)
        groups3 = defaultdict(list)
        for i, (c, sql, s, ex) in enumerate(cand):
            if ex.status == 'ok':
                groups3[s].append(i)
        if groups3:
            best_sig3 = max(groups3, key=lambda s: (len(groups3[s]), -min(groups3[s])))
            pick3 = cand[min(groups3[best_sig3])][1]
        else:
            pick3 = cand[0][1]
        correct['P3_consensus_with_empty'] += score(pick3)

        # ---- STACK with e022 deterministic repair ----
        # P4: repair EACH candidate first, then exec-consensus over repaired (non-empty ok)
        rcand = []
        for c, sql, s, ex in cand:
            rsql = repair(sql, db)
            rs, rex = sig(rsql, db)
            rcand.append((c, rsql, rs, rex))
        rgroups = defaultdict(list)
        for i, (c, sql, s, ex) in enumerate(rcand):
            if ex.status == 'ok' and ex.n_rows > 0:
                rgroups[s].append(i)
        if rgroups:
            bs = max(rgroups, key=lambda s: (len(rgroups[s]), -min(rgroups[s])))
            pick4 = rcand[min(rgroups[bs])][1]
        else:
            pick4 = repair(pick2, db)
        correct['P4_repair_then_consensus'] += score(pick4)
        p4_pick[k] = pick4

        # ---- regen-ceiling cross-tab: split the oracle gap into selection vs regen territory ----
        p4_ok = score(pick4)                                   # is P4 pick correct
        p4_sig, p4_ex = sig(pick4, db)
        trigger = (p4_ex.status != 'ok') or (p4_ex.n_rows == 0)   # exec-feedback would fire
        rc = reg  # shorthand
        rc['n'] += 1
        rc['p4_wrong'] += (not p4_ok)
        if not pool_correct:                                   # ALL 6 configs wrong = regen territory
            rc['all_wrong'] += 1
            if trigger:
                rc['all_wrong_trigger'] += 1                   # regen has an execution signal to act on
        if pool_correct and not p4_ok:
            rc['selection_miss'] += 1                          # in-pool but P4 selected wrong (selection territory)
        if trigger:
            rc['trigger_fires'] += 1
            rc['trigger_wrong'] += (not p4_ok)
            rc['trigger_falsefire'] += p4_ok                   # fires on a CORRECT turn (regen must not break)

        # P7: execution SHAPE prior. If question is scalar-type (count/agg), restrict consensus to
        # repaired candidates whose result is exactly (1 row, 1 col); else fall back to P4 pick.
        q = runs[CONFIGS[0]][k]['question']
        pick7 = pick4
        if is_scalar_q(q):
            shp = defaultdict(list)
            for i, (c, sql, s, ex) in enumerate(rcand):
                if ex.status == 'ok' and ex.n_rows == 1 and len(ex.columns) == 1:
                    shp[s].append(i)
            if shp:
                bshp = max(shp, key=lambda s: (len(shp[s]), -min(shp[s])))
                pick7 = rcand[min(shp[bshp])][1]
        correct['P7_shape_prior'] += score(pick7)

        # P5: exec-consensus first (P2 winner), then repair the single winner
        correct['P5_consensus_then_repair'] += score(repair(pick2, db))

        # P6: best-single (e017) with repair only  (= e022 stack analog, selection off)
        correct['P6_repair_best_single'] += score(repair(cand[0][1], db))

    print(f'\n=== selection policies (all GOLD-FREE) QM-TS ===')
    print(f'  best-single (max per-config)     {100*best_single:.2f}')
    for p in ['P0_best_single', 'P1_valid_priority', 'P2_exec_consensus', 'P3_consensus_with_empty',
              'P6_repair_best_single', 'P5_consensus_then_repair', 'P4_repair_then_consensus',
              'P7_shape_prior']:
        print(f'  {p:32s} {100*correct[p]/n:.2f}   (Δ vs best-single {100*(correct[p]/n-best_single):+.2f})')
    print(f'  ORACLE (any config correct)      {100*oracle/n:.2f}   (headroom {100*(oracle/n-best_single):+.2f})')
    print(f'\n  P2 route distribution: {dict(route_counts)}')

    print(f'\n=== REGEN CEILING (zero-cost): where can execution-feedback regen even help? ===')
    pw = reg['p4_wrong']
    print(f'  P4 wrong turns                         : {pw}/{n} = {100*pw/n:.1f}%')
    print(f'  ├ SELECTION territory (in-pool, missed): {reg["selection_miss"]:4d}  '
          f'({100*reg["selection_miss"]/pw:.0f}% of wrong) -> needs a better SELECTOR (dead: learned 71.82)')
    print(f'  └ REGEN territory (ALL 6 configs wrong): {reg["all_wrong"]:4d}  '
          f'({100*reg["all_wrong"]/pw:.0f}% of wrong) -> only NEW generation can fix')
    aw, awt = reg['all_wrong'], reg['all_wrong_trigger']
    print(f'      of which exec-trigger fires (empty/error, regen has a signal): {awt}/{aw} = '
          f'{100*awt/aw if aw else 0:.0f}%')
    tf, tw, tff = reg['trigger_fires'], reg['trigger_wrong'], reg['trigger_falsefire']
    print(f'\n  exec-trigger (P4 pick empty/error) fires on {tf} turns: '
          f'{tw} wrong / {tff} CORRECT (false-fire {100*tff/tf if tf else 0:.0f}%)')
    print(f'  --> regen ADDRESSABLE ceiling = all-wrong ∩ trigger = {awt} turns = '
          f'{100*awt/n:.1f}pp  (× e025 ~6-15% realistic fix = +{0.06*awt/n*100:.2f}~{0.15*awt/n*100:.2f}pp)')

    # ---- official evaluator on the P4 selection (definitive QM/IM × EX/TS) ----
    os.makedirs('src/experiments/e040_exec_select', exist_ok=True)
    by_dlg = defaultdict(dict)
    for (d, tt), s in p4_pick.items():
        by_dlg[int(d)][tt] = s if s.strip() else 'SELECT *'
    pred_path = 'src/experiments/e040_exec_select/pred_p4.sql'
    with open(pred_path, 'w', encoding='utf-8') as f:
        for i in range(max(by_dlg) + 1):
            if i > 0:
                f.write('\n')
            for j in sorted(by_dlg.get(i, {})):
                f.write(by_dlg[i][j] + '\n')

    from mtsql.common import bootstrap_paths, dataset_dir
    bootstrap_paths()
    from mtsql.evaluation.official import _parse_im
    from mtsql.data.loader import load_dialogues
    from util.example import Example
    Example.configuration('sparc')
    dev = load_dialogues('sparc', 'dev')
    print('\n=== OFFICIAL evaluator on P4 (repair_then_consensus) ===')
    for tag, db_dir in (('ts', 'database-testsuite'), ('ex', 'database')):
        Example.evaluator.change_database(os.path.join(dataset_dir('sparc'), db_dir))
        rpt = f'src/experiments/e040_exec_select/dev_{tag}_p4.txt'
        qm_em, qm_exec = Example.evaluator.accuracy(pred_path, dev, rpt, etype='all')
        im_em, im_exec = _parse_im(rpt)
        print(f'  {tag.upper()}: QM-EM {100*qm_em:.2f}  QM-{tag.upper()} {100*qm_exec:.2f}  '
              f'IM-EM {100*im_em:.2f}  IM-{tag.upper()} {100*im_exec:.2f}')


if __name__ == '__main__':
    main()
