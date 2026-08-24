#!/usr/bin/env python3
"""e042 Phase-0b probe (zero-API): the TRUE CEILING of the core module (two-stage transition retrieval).

Past Pi failed at 1.03 matches/turn. Is that a fixable YIELD problem or does train genuinely lack the
signal? Measures on dev, using GOLD for oracle from/target Role-States:

  for each dev turn:
    from_rs   = Role-State of gold PREV sql (the "from" state)
    target_rs = Role-State of gold CUR sql (the structure we WANT the exemplar to demonstrate)
    op        = classify_op(cur_q)
  YIELD          : # same-op train transitions isomorphic on from_rs (reproduce the 1.03?)
  Pi CEILING     : frac of turns with >=1 isomorphic match whose TARGET rs == dev target_rs
                   (an exemplar that shows the CORRECT structure -> if model copies it, could fix)
  ADDRESSABLE    : same, restricted to turns e017 got WRONG (the real headroom Pi can touch)
  RELAXED        : same-op target-match without the isomorphism filter (does relaxing raise yield?)

Usage: PYTHONPATH=src:. /home/fxy/software/miniconda3/envs/CoE-SQL/bin/python \
          src/experiments/e042_density/retrieval_probe.py
"""
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), 'src'))
from mtsql.state.rolestate import vector as rs_vector
from mtsql.planning.transition import classify_op
from t2sql.genutil import ex_correct


def main():
    buckets = json.load(open('src/runs/_transition_index_sparc_v2.json', encoding='utf-8'))
    # index target-rs sets per op for fast lookup
    by_op_iso = defaultdict(lambda: defaultdict(list))   # op -> from_rs(tuple) -> [target_rs tuple]
    by_op_all = defaultdict(list)                         # op -> [target_rs tuple]
    for op, ts in buckets.items():
        for t in ts:
            prs = tuple(t['prev_rs']) if t.get('prev_rs') else None
            trs = tuple(t['rs']) if t.get('rs') else None
            if trs is None:
                continue
            by_op_all[op].append(trs)
            if prs is not None:
                by_op_iso[op][prs].append(trs)

    rows = [json.loads(l) for l in open('src/runs/e017_think_qwen/traces.jsonl', encoding='utf-8') if l.strip()]
    by_dlg = defaultdict(dict)
    for t in rows:
        by_dlg[t['dialog_id']][t['turn_id']] = t

    yld = []
    n_fu = ceil_iso = ceil_relax = 0
    wrong_fu = wrong_ceil_iso = 0
    for t in rows:
        if t['turn_id'] == 0:
            continue                                     # follow-ups only (transition matters)
        prev = by_dlg[t['dialog_id']].get(t['turn_id'] - 1)
        if prev is None:
            continue
        from_rs = rs_vector(prev['gold'])
        target_rs = rs_vector(t['gold'])
        if from_rs is None or target_rs is None:
            continue
        op = classify_op(t['question'])
        n_fu += 1
        iso = by_op_iso[op].get(from_rs, [])
        yld.append(len(iso))
        has_iso_relevant = target_rs in iso
        has_relax_relevant = target_rs in by_op_all[op]
        ceil_iso += has_iso_relevant
        ceil_relax += has_relax_relevant
        wrong = not ex_correct(t['pred_sql'], t['gold'], t['db_id'])
        if wrong:
            wrong_fu += 1
            wrong_ceil_iso += has_iso_relevant

    import statistics as s
    print(f'follow-up dev turns={n_fu}\n')
    print('=== YIELD (isomorphic same-op matches per turn, oracle from-state) ===')
    print(f'  mean={s.mean(yld):.2f}  median={int(s.median(yld))}  '
          f'turns with 0 iso matches={100*sum(1 for y in yld if y==0)/len(yld):.0f}%  '
          f'>=2={100*sum(1 for y in yld if y>=2)/len(yld):.0f}%')
    print('\n=== Pi CEILING (an available exemplar shows the CORRECT target structure) ===')
    print(f'  isomorphic-filtered : {ceil_iso}/{n_fu} = {100*ceil_iso/n_fu:.0f}% of follow-ups')
    print(f'  same-op relaxed     : {ceil_relax}/{n_fu} = {100*ceil_relax/n_fu:.0f}% (relaxing iso raises availability)')
    print('\n=== ADDRESSABLE headroom (WRONG follow-ups with a correct-structure exemplar) ===')
    print(f'  wrong follow-ups={wrong_fu}; of them isomorphic-relevant available: '
          f'{wrong_ceil_iso}/{wrong_fu} = {100*wrong_ceil_iso/wrong_fu:.0f}%  '
          f'(= {100*wrong_ceil_iso/1203:.1f}pp of QM-TS oracle ceiling for Pi)')


if __name__ == '__main__':
    main()
