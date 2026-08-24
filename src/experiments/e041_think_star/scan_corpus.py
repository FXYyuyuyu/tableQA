#!/usr/bin/env python3
"""e041 Phase 0a (zero-API): scan existing train runs for STaR-corpus viability.

Answers the two review questions with DATA:
  Q1 quality/cleaning: TS-correct (=ex_correct, official test-suite) count per config; think-trace
     length distribution; degenerate rate (truncated / too-short / no-SQL); dirty-recovery count.
  Q2 multi-config: union coverage across all configs + each config's MARGINAL contribution ->
     decides whether to integrate ds7b/others in Phase 0b.

Usage: PYTHONPATH=src:. /home/fxy/software/miniconda3/envs/CoE-SQL/bin/python \
          src/experiments/e041_think_star/scan_corpus.py
"""
import json
import os
import re
import sys
from collections import defaultdict

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), 'src'))
from t2sql.genutil import ex_correct

RUNS = {'e024_train_mining': 'mining', 'e031_e014_train': 'e014(iso+reason)',
        'e038b_train_e020': 'e020(think+iso)', 'e038a_train_e008a': 'e008a(state-hist)',
        'e038c_train_e005': 'e005(full)'}

TH = re.compile(r'<think>(.*?)</think>', re.S)


def think_of(resp):
    resp = resp or ''
    m = TH.search(resp)
    if m:
        return m.group(1).strip(), True                      # complete think
    if '<think>' in resp and '</think>' not in resp:
        return resp.split('<think>', 1)[1].strip(), False    # truncated
    return '', None                                          # no think block


def pct(xs, p):
    if not xs:
        return 0
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))]


def load(run):
    return [json.loads(l) for l in open(f'src/runs/{run}/traces.jsonl', encoding='utf-8') if l.strip()]


def main():
    train_total = 9025
    correct_by_key = defaultdict(set)          # (dialog,turn) -> set of configs with a TS-correct trace
    per = {}
    for run, tag in RUNS.items():
        rows = load(run)
        by_dlg = defaultdict(dict)
        for t in rows:
            by_dlg[str(t['dialog_id'])][t['turn_id']] = t
        n = ncorr = nthink_ok = ntrunc = nshort = ndirty = 0
        lens = []
        for t in rows:
            n += 1
            ok = ex_correct(t['pred_sql'], t['gold'], t['db_id'])
            th, complete = think_of(t.get('response'))
            if ok:
                ncorr += 1
                correct_by_key[(str(t['dialog_id']), t['turn_id'])].add(tag)
                # quality of the CORRECT-trace think (what STaR would train on)
                if complete is True and len(th) >= 100 and t['pred_sql'].strip():
                    nthink_ok += 1
                    lens.append(len(th))
                elif complete is False:
                    ntrunc += 1
                elif len(th) < 100:
                    nshort += 1
                # dirty-recovery: prev turn (same dialog) wrong, current correct
                prev = by_dlg[str(t['dialog_id'])].get(t['turn_id'] - 1)
                if prev is not None and not ex_correct(prev['pred_sql'], prev['gold'], prev['db_id']):
                    ndirty += 1
        per[run] = dict(tag=tag, n=n, ncorr=ncorr, rate=ncorr / n, nthink_ok=nthink_ok,
                        ntrunc=ntrunc, nshort=nshort, ndirty=ndirty,
                        len_p50=pct(lens, .5), len_p90=pct(lens, .9))

    print(f'=== per-config (subset = {per[list(RUNS)[0]]["n"]} of {train_total} train turns) ===')
    print(f'{"config":26s}{"TS-ok":>7s}{"rate":>6s}{"clean-think":>12s}{"trunc":>6s}{"short":>6s}'
          f'{"dirty-rec":>10s}{"thinkP50/P90":>14s}')
    for run, tag in RUNS.items():
        p = per[run]
        print(f'{tag:26s}{p["ncorr"]:7d}{100*p["rate"]:5.0f}%{p["nthink_ok"]:12d}{p["ntrunc"]:6d}'
              f'{p["nshort"]:6d}{p["ndirty"]:10d}   {p["len_p50"]}/{p["len_p90"]}')

    # union coverage + marginal contribution (greedy order by size)
    print(f'\n=== Q2 multi-config union coverage ===')
    uniq = len(correct_by_key)
    subset = per[list(RUNS)[0]]['n']
    print(f'unique turns with >=1 TS-correct trace: {uniq}  '
          f'(= {100*uniq/subset:.0f}% of the {subset} subset, {100*uniq/train_total:.0f}% of full {train_total})')
    order = sorted(RUNS.values(), key=lambda tg: -sum(1 for v in correct_by_key.values() if tg in v))
    seen = set()
    cum = 0
    print(f'  greedy marginal coverage (unique turns each config ADDS):')
    for tag in order:
        add = sum(1 for k, v in correct_by_key.items() if tag in v and k not in seen)
        for k, v in correct_by_key.items():
            if tag in v:
                seen.add(k)
        cum += add
        print(f'    +{tag:22s} adds {add:4d}  (cum {cum} = {100*cum/subset:.0f}% of subset)')
    # how many turns have MULTIPLE correct configs (redundancy) vs single (fragile)
    multi = sum(1 for v in correct_by_key.values() if len(v) >= 2)
    print(f'  turns with >=2 correct configs: {multi}/{uniq} = {100*multi/uniq:.0f}% (rest single-config)')


if __name__ == '__main__':
    main()
