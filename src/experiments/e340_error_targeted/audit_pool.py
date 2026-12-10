#!/usr/bin/env python3
"""Reuse the frozen e339 selector; add dialogue coverage, fallback and paired IM audits.

Usage: audit_pool.py <sparc|cosql> <train|dev> <candidate ...>
All labels are evaluation-only. Outputs never alter generation or selection.
"""
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

ds, split = sys.argv[1:3]
requested = sys.argv[3:]
prefix = {('sparc', 'train'): 'e340s_', ('cosql', 'train'): 'e340t_',
          ('sparc', 'dev'): 'e340sd_', ('cosql', 'dev'): 'e340cd_'}[(ds, split)]
os.environ['CAND_PREFIX'] = prefix
trace_maps = {}
for name in requested:
    traces = list(map(json.loads, open(f'src/runs/{prefix}{name}/traces.jsonl')))
    groups = defaultdict(list)
    for row in traces:
        groups[str(row['dialog_id'])].append(row)
    for did, rows in groups.items():
        expected = rows[0]['n_turns']
        if sorted(row['turn_id'] for row in rows) != list(range(expected)):
            raise RuntimeError(f'{prefix}{name}: incomplete or duplicate dialogue {did}')
    trace_maps[name] = {(str(row['dialog_id']), int(row['turn_id'])): row for row in traces}

# Keep candidate preparation, test-suite labels and selector identical to e339.
source = Path('src/experiments/e339_diverse_prompts/div_eval.py')
exec(compile(source.read_text(), str(source), 'exec'), globals())

expected_keys = {(str(t['did']), int(t['tid'])) for t in BASE}
for name, traces in trace_maps.items():
    if set(traces) != expected_keys:
        raise RuntimeError(f'{name}: candidate and baseline turn sets differ')
    for turn in BASE:
        row = traces[(str(turn['did']), int(turn['tid']))]
        if (row['db_id'], row['question'], row['gold']) != (turn['db'], turn['q'], turn['gold']):
            raise RuntimeError(f'{name}: candidate and baseline questions differ')

import numpy as np

def dialogue_flags(flags):
    out = defaultdict(list)
    for turn, flag in zip(BASE, flags):
        out[str(turn['did'])].append(bool(flag))
    return {did: all(values) for did, values in out.items()}

def paired_im(before, after):
    dids = sorted(before)
    values = np.asarray([int(after[d]) - int(before[d]) for d in dids])
    rng = np.random.default_rng(340)
    draws = values[rng.integers(0, len(values), size=(10000, len(values)))].mean(axis=1) * 100
    return [round(float(x), 3) for x in np.quantile(draws, [0.025, 0.975])]

def database_im(before, after):
    db_by_did = {str(t['did']): t['db'] for t in BASE}
    counts = defaultdict(lambda: [0, 0])
    for did in before:
        counts[db_by_did[did]][0] += int(after[did]) - int(before[did])
        counts[db_by_did[did]][1] += 1
    values = np.asarray(list(counts.values()))
    picks = np.random.default_rng(340).integers(0, len(values), size=(10000, len(values)))
    sampled = values[picks].sum(axis=1)
    draws = sampled[:, 0] / sampled[:, 1] * 100
    return [round(float(x), 3) for x in np.quantile(draws, [0.025, 0.975])]

baseline_flags = [row['ok'] for row in W0]
baseline_dialogues = dialogue_flags(baseline_flags)
coverage_before = [any(c['ok'] for c in turn['cands']) for turn in BASE]
coverage_dialogues = dialogue_flags(coverage_before)
report = dict(dataset=ds, split=sp, metric='train synthetic TS' if sp == 'train' else 'official dev TS',
              n_turns=len(BASE), n_dialogues=len(baseline_dialogues),
              baseline=dict(qm=q0, im=i0, turn_coverage=100 * sum(coverage_before) / len(BASE),
                            dialogue_coverage=100 * sum(coverage_dialogues.values()) / len(coverage_dialogues)),
              candidates={})
novel_cases = []
for name in requested:
    candidate = X[name]
    rows = [trace_maps[name][(str(t['did']), int(t['tid']))] for t in BASE]
    flags = [bool(c['ok']) for c in candidate]
    after_coverage = [a or b for a, b in zip(coverage_before, flags)]
    after_dialogues = dialogue_flags(after_coverage)
    fb = [i for i, row in enumerate(rows) if 'PREFILL_FALLBACK' in row['response']]
    item = dict(single_qm=100 * sum(flags) / len(flags),
                new_turn_coverage=sum(b and not a for a, b in zip(coverage_before, flags)),
                new_dialogue_coverage=sum(after_dialogues[d] and not coverage_dialogues[d] for d in after_dialogues),
                fallbacks=len(fb), fallback_correct=sum(flags[i] for i in fb),
                fallback_accuracy=100 * sum(flags[i] for i in fb) / len(fb) if fb else None,
                empty_sql=sum(not row['pred_sql'] for row in rows), modes={})
    item['P3_accuracy_on_fallback_turns'] = 100 * sum(BASE[i]['cands'][3]['ok'] for i in fb) / len(fb) if fb else None
    non_fb = [i for i in range(len(BASE)) if i not in set(fb)]
    item['nonfallback_accuracy'] = 100 * sum(flags[i] for i in non_fb) / len(non_fb) if non_fb else None
    item['P3_accuracy_on_nonfallback_turns'] = 100 * sum(BASE[i]['cands'][3]['ok'] for i in non_fb) / len(non_fb) if non_fb else None
    for i, (covered, correct) in enumerate(zip(coverage_before, flags)):
        if covered or not correct: continue
        turn, row = BASE[i], rows[i]
        history = [trace_maps[name][(str(turn['did']), j)]['question'] for j in range(int(turn['tid']))]
        novel_cases.append(dict(evaluation_only=True, dataset=ds, split=sp, candidate=name,
                                did=turn['did'], tid=turn['tid'], db=turn['db'], question=turn['q'],
                                history=history, candidate_sql=candidate[i]['sql'], baseline_sql=W0[i]['sql'],
                                gold=turn['gold'], fallback=i in fb,
                                dialogue_now_covered=after_dialogues[str(turn['did'])],
                                pool_sql=[c['sql'] for c in turn['cands']]))
    for mode, replacement in [('eighth', None), ('replace_P3', 3), ('eighth_abstain_fallback', None)]:
        pool = build(candidate, replacement)
        if mode == 'eighth_abstain_fallback':
            pool = S.set_ctx([dict(turn, cands=turn['cands'][:-1]) if i in fb else turn
                              for i, turn in enumerate(pool)])
        winners, qm, im, _ = score(pool)
        new_flags = [row['ok'] for row in winners]
        new_dialogues = dialogue_flags(new_flags)
        wins = [d for d in baseline_dialogues if new_dialogues[d] and not baseline_dialogues[d]]
        losses = [d for d in baseline_dialogues if baseline_dialogues[d] and not new_dialogues[d]]
        per_db = defaultdict(lambda: Counter(turn_wins=0, turn_losses=0, dialogue_wins=0, dialogue_losses=0))
        by_did = {}
        for t, before, after in zip(BASE, baseline_flags, new_flags):
            by_did[str(t['did'])] = t['db']
            per_db[t['db']]['turn_wins'] += bool(after and not before)
            per_db[t['db']]['turn_losses'] += bool(before and not after)
        for d in wins: per_db[by_did[d]]['dialogue_wins'] += 1
        for d in losses: per_db[by_did[d]]['dialogue_losses'] += 1
        item['modes'][mode] = dict(qm=qm, im=im, delta_qm=qm-q0, delta_im=im-i0,
                                  turn_wins=sum(b and not a for a,b in zip(baseline_flags,new_flags)),
                                  turn_losses=sum(a and not b for a,b in zip(baseline_flags,new_flags)),
                                  dialogue_wins=wins, dialogue_losses=losses,
                                  im_paired_bootstrap_95ci=paired_im(baseline_dialogues,new_dialogues),
                                  im_database_bootstrap_95ci=database_im(baseline_dialogues,new_dialogues),
                                  by_database=dict(per_db))
    report['candidates'][name] = item
out = Path(f'src/experiments/e340_error_targeted/im_audit_{ds}_{sp}.json')
out.write_text(json.dumps(report, ensure_ascii=False, indent=2))
Path(f'src/experiments/e340_error_targeted/novel_cases_{ds}_{sp}.jsonl').write_text(
    ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in novel_cases))
print('IM_AUDIT', str(out), flush=True)
for name, item in report['candidates'].items():
    print(name, 'single', round(item['single_qm'], 2), 'new_turns', item['new_turn_coverage'],
          'new_dialogues', item['new_dialogue_coverage'], 'fallbacks', item['fallbacks'],
          'fallback_accuracy', item['fallback_accuracy'], flush=True)
