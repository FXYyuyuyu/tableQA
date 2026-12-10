#!/usr/bin/env python3
"""Post-completion diagnostics from sealed labels; no new SQL/model calls or tuning.

These comparisons explain the completed experiment. They do not reopen its gate.
Previous-turn teacher strata are observational: the entire prior history can differ.
"""
import hashlib
import json
import math
import pickle
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

from trace_integrity import validate_completed_dialogues
from eval.exec_eval import postprocess, remove_distinct

H = Path(__file__).resolve().parent
R = H.parents[2]
ARMS = ('own', 'pool_raw', 'pool_norm')


@lru_cache(maxsize=65536)
def normalize(sql):
    return remove_distinct(postprocess(sql)) if sql else sql


def exact_p(wins, losses):
    n = wins + losses
    return min(1., 2 * sum(math.comb(n, k) for k in range(min(wins, losses) + 1)) / 2**n) if n else 1.


def paired(rows, old, new):
    by = defaultdict(list)
    depth = defaultdict(Counter)
    events = []
    for t, a, b in zip(rows, old, new):
        key = str(t['did'])
        by[key].append((t, a, b))
        category = 'win' if b and not a else 'loss' if a and not b else 'unchanged'
        depth[str(int(t['tid']) + 1)][category] += 1
        if a != b:
            events.append(dict(did=key, tid=int(t['tid']), db=t['db'], question=t['q'], change=category))
    gains, losses = [], []
    damage = []
    win_locs = Counter()
    for did, seq in by.items():
        before = all(a for _, a, _ in seq)
        after = all(b for _, _, b in seq)
        if after and not before:
            gains.append(did)
        if before and not after:
            losses.append(did)
            t = next(t for t, _, b in seq if not b)
            damage.append(dict(did=did, db=t['db'], first_new_error_tid=int(t['tid']), question=t['q']))
        for _, a, b in seq:
            if b and not a:
                win_locs['becomes_complete' if after else 'still_incomplete'] += 1
    return dict(turn_wins=sum(b and not a for a, b in zip(old, new)),
                turn_losses=sum(a and not b for a, b in zip(old, new)),
                dialogue_wins=len(gains), dialogue_losses=len(losses),
                gained_dialogues=gains, lost_dialogues=losses,
                first_errors_in_previously_complete=damage,
                gain_locations=dict(win_locs), by_depth={k: dict(v) for k, v in sorted(depth.items(), key=lambda x: int(x[0]))},
                exact_two_sided_dialogue_p=exact_p(len(gains), len(losses)), changed_turns=events)


def coverage_summary(rows, flags):
    by = defaultdict(list)
    for t, ok in zip(rows, flags):
        by[str(t['did'])].append(ok)
    return dict(covered_turns=sum(flags), qm_oracle=100*sum(flags)/len(flags),
                complete_covered_dialogues=sum(all(v) for v in by.values()),
                im_oracle=100*sum(all(v) for v in by.values())/len(by))


def main():
    report = json.loads((H / 'report.json').read_text())
    assert report['dev_position'] is None
    verification = json.loads((H / 'verification.json').read_text())
    mismatches = [p for p, sha in verification['files'].items() if hashlib.sha256((R / p).read_bytes()).hexdigest() != sha]
    assert not mismatches, mismatches
    cache = pickle.loads((H / 'candidate_cache.pkl').read_bytes())
    assert all(v['error'] is None for v in cache.values())
    extra = json.loads((R / 'src/experiments/e341_grain_audit/labels_extra_cosql.json').read_text())
    output = dict(as_of_client_date='2026-11-09', scope='post-completion diagnostic, no strategy selection or new labels',
                  original_verification_hashes_match=True, original_verified_files=len(verification['files']),
                  cached_sql_labels=len(cache), unknowns=0, datasets={})
    for ds, protocols in report['datasets'].items():
        anat = pickle.loads((R / f'src/experiments/e340_error_targeted/anat_{ds}_train.pkl').read_bytes())
        rows = anat['turns']
        dialogs = list(map(json.loads, (H / f'dialogs_{ds}.jsonl').read_text().splitlines()))
        validate_completed_dialogues(dialogs)
        trace = {(str(d['did']), int(t['tid'])): t for d in dialogs for t in d['turns']}
        assert len(trace) == len(rows)
        feedback = {(str(t['did']), int(t['tid'])): t for t in json.loads((H / f'feedback_{ds}.json').read_text())}
        packets = {arm: [cache[(ds, trace[(str(t['did']), int(t['tid']))]['arms'][arm]['pred_sql'] or '', t['gold'], t['db'])]['value'] for t in rows] for arm in ARMS}
        first = [t for t in rows if int(t['tid']) == 0]
        for t in first:
            arms = trace[(str(t['did']), 0)]['arms']
            assert len({arms[a]['pred_sql'] for a in ARMS}) == 1
            assert len({arms[a]['requests'][0]['prompt_sha256'] for a in ARMS}) == 1
        dsout = dict(complete_dialogues=len(dialogs), complete_turns=len(rows), first_turns_identical=len(first), protocols={})
        for protocol, e in protocols.items():
            label_key = 'extended' if protocol == 'extended' else 'normal'
            old = [list(map(bool, v)) for v in anat['OK']]
            if protocol == 'extended':
                for i, t in enumerate(rows):
                    if (R / 'src/experiments/e341_grain_audit/suite_cosql_extra_v1' / t['db']).exists():
                        for k, sql in enumerate(t['sqls']):
                            if old[i][k]:
                                v = extra['\x1f'.join((sql, t['gold'], t['db']))]
                                assert not v['error']
                                old[i][k] = bool(v['ok'])
            flags = {a: [bool(p['labels'][p['sql']][label_key]['ts']) for p in packets[a]] for a in ARMS}
            original_coverage = [any(v) for v in old]
            coverage = {'original_seven': coverage_summary(rows, original_coverage)}
            for a in ARMS:
                assert sum(flags[a]) * 100 / len(rows) == e['chains'][a + '_raw']['qm']
                assert all(p['labels'][p['sql']] == p['labels'][p['normalized']] for p in packets[a])
                for position in ('replace0', 'add8'):
                    revised = [ok or any(v[1:] if position == 'replace0' else v) for ok, v in zip(flags[a], old)]
                    coverage[a+'_'+position] = dict(**coverage_summary(rows, revised),
                        new_covered_turns=sum(b and not x for x, b in zip(original_coverage, revised)),
                        lost_covered_turns=sum(x and not b for x, b in zip(original_coverage, revised)))
            old_by_key = {(str(t['did']), int(t['tid'])): i for i, t in enumerate(rows)}
            teacher_flags = {}
            for i, t in enumerate(rows):
                f = feedback[(str(t['did']), int(t['tid']))]
                teacher_flags[(str(t['did']), int(t['tid']))] = {}
                for arm, key in [('pool_raw', 'raw'), ('pool_norm', 'normalized')]:
                    matches = {old[i][k] for k, sql in enumerate(t['sqls']) if normalize(sql) == normalize(f[key])}
                    assert len(matches) == 1, (ds, protocol, t['did'], t['tid'], matches)
                    teacher_flags[(str(t['did']), int(t['tid']))][arm] = matches.pop()
            comparisons = {}
            for arm in ARMS[1:]:
                result = paired(rows, flags['own'], flags[arm])
                strata = defaultdict(Counter)
                for i, t in enumerate(rows):
                    tid = int(t['tid'])
                    if tid == 0:
                        continue
                    key = (str(t['did']), tid - 1)
                    previous_own = flags['own'][old_by_key[key]]
                    previous_teacher = teacher_flags[key][arm]
                    name = f'previous_own_{int(previous_own)}_teacher_{int(previous_teacher)}'
                    a, b = flags['own'][i], flags[arm][i]
                    strata[name]['turns'] += 1
                    strata[name]['wins' if b and not a else 'losses' if a and not b else 'unchanged'] += 1
                result['previous_turn_label_strata_observational'] = {k: dict(v) for k, v in strata.items()}
                comparisons[arm + '_vs_own'] = result
            signatures = {}
            for arm in ARMS:
                counts = Counter()
                for i, p in enumerate(packets[arm]):
                    a, b = (p['executions'][p[k]] for k in ('sql', 'normalized'))
                    sa, sb = (v['sig'] if v else None for v in (a, b))
                    counts['sql_changed'] += p['sql'] != p['normalized']
                    if sa == sb:
                        continue
                    counts['signature_changed'] += 1
                    counts['correct' if flags[arm][i] else 'incorrect'] += 1
                    before = sum(sa is not None and sa == s for s in anat['SG'][i])
                    after = sum(sb is not None and sb == s for s in anat['SG'][i])
                    counts['old_pool_support_decreased' if after < before else 'old_pool_support_increased' if after > before else 'old_pool_support_equal'] += 1
                    if flags[arm][i] and after < before:
                        counts['correct_candidate_support_decreased'] += 1
                signatures[arm] = dict(counts)
            controls = {}
            for pos, copies in e['copy_controls'].items():
                main = e['pools']['pool_norm_normalized_' + pos]
                controls[pos] = dict(main_delta_qm=main['delta_qm'], main_delta_im=main['delta_im'],
                    best_copy_qm=max(c['qm'] for c in copies), best_copy_im=max(c['im'] for c in copies),
                    copy_control_deltas=[dict(source_slot=c['source_slot'], delta_qm=c['qm']-e['baseline']['qm'], delta_im=c['im']-e['baseline']['im']) for c in copies],
                    failed_conditions=[name for name, passed in [('qm_non_decrease', main['delta_qm'] >= -1e-8), ('im_positive', main['delta_im'] > 1e-8), ('not_below_own_and_raw_or_copy_controls', all(main['qm'] >= c['qm']-1e-8 and main['im'] >= c['im']-1e-8 for c in copies + [e['pools'][a+'_normalized_'+pos] for a in ('own', 'pool_raw')]))] if not passed])
            dsout['protocols'][protocol] = dict(paired_history=comparisons, normalization_signature_audit=signatures, gate_audit=controls, pool_coverage=coverage)
        output['datasets'][ds] = dsout
    (H / 'completion_analysis.json').write_text(json.dumps(output, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({ds: {p: {a: {k: v[k] for k in ('turn_wins','turn_losses','dialogue_wins','dialogue_losses','gain_locations')} for a,v in d['paired_history'].items()} for p,d in x['protocols'].items()} for ds,x in output['datasets'].items()}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
