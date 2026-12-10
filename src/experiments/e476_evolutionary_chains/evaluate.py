"""Frozen train selector and 40-instance train-suite scoring, including full dialogue state."""
import argparse
import json
import pickle
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

from policy import ARMS, EXPS, HERE, execute
from prepare import archive

def read(path):
    return json.loads(path.read_text())


def metrics(rows, labels):
    grouped = defaultdict(list)
    for row, grade in zip(rows, labels):
        grouped[row['did']].append(grade)
    return {level + '-' + m: 100 * sum(flags) / len(flags)
            for m in ('em', 'ts', 'ex')
            for level, flags in [('QM', [v[m] for v in labels]),
                                 ('IM', [all(v[m] for v in g) for g in grouped.values()])]}


def flips(pairs):
    pairs = list(pairs)
    return [sum(x > y for x, y in pairs), sum(x < y for x, y in pairs)]


def evaluate(ds, full=False):
    sys.path.insert(0, str(EXPS / 'e471_repaired_consensus'))
    from selection import select_rows, E
    from score_trial import comparison, paired_counts, score_job
    ar = EXPS / 'e392_history_factorial'
    panel = set(read(HERE / 'panels.json')[ds]['ids'])
    source = {r['did']: r for r in archive(ds) if full or r['did'] in panel}
    if full:
        assert len(source) == {'sparc': 420, 'cosql': 600}[ds]
    else:
        assert set(source) == panel
    trajectories = {i: read(HERE / 'dialogs' / f'{ds}-{i}.json') for i in source}
    meta = read(EXPS / 'e383_baseline_interface' / f'pool_{ds}_scoped_values.json')
    frozen = read(EXPS / 'e422_observed_exclusion' / f'paired_train_{ds}.json')
    inputs, jobs = [], set()
    arms = ('archive', *ARMS)
    requests = {a: Counter() for a in ARMS}
    triggers = {a: Counter() for a in ARMS}
    for index, row in enumerate(meta):
        did, tid, db = row['did'], row['tid'], row['db']
        if did not in source:
            continue
        trajectory = trajectories[did]
        ref = source[did]
        assert ref['db'] == trajectory['db'] == db and len(trajectory['turns']) == len(ref['turns'])
        old = ref['turns'][tid]['arms']['independent']['chains']
        assert all(c['question'] == row['q'] for c in old)
        sequences = {'archive': [c['pred_sql'] for c in old]}
        tr = trajectory['turns'][tid]
        assert set(tr) == set(ARMS)
        for a, slots in tr.items():
            assert len(slots) == 7
            sequences[a] = [c['sql'] for c in slots]
            requests[a].update(c['request'] for c in slots)
            triggers[a].update(c['op'] for c in slots if c['op'])
        inputs.append((index, row, sequences))
        jobs.update((ds, s, row['gold'], db) for seq in sequences.values() for s in seq)
    assert len(inputs) == sum(len(d['turns']) for d in source.values())
    rows = select_rows(ds, inputs, jobs, arms, pickle.loads((ar/'candidate_cache.pkl').read_bytes()),
                       E.load_frozen(), frozen)
    jobs = {('train', ds, r['db'], s, r['gold']) for r in rows for v in r['arms'].values()
            for s in [v['chosen'], *v['slots']]}
    # Score raw SQL only after generation, to distinguish donor quality from repaired-slot TS.
    for r in rows:
        turn = trajectories[r['did']]['turns'][r['tid']]
        jobs.update(('train', ds, r['db'], c['sql'], r['gold']) for mode in ('independent','m2') for c in turn[mode])
    with ProcessPoolExecutor(6) as pool:
        scores = dict(pool.map(score_job, sorted(jobs), chunksize=3))
    calibration = {(r['did'], r['tid']): r for r in read(EXPS/'e448_cluster_scores'/f'calibration_{ds}.json')}
    for r in rows:
        grade = lambda s: scores['train', ds, r['db'], s, r['gold']]
        r['labels'] = {a: grade(v['chosen']) for a, v in r['arms'].items()}
        r['slot_labels'] = {a: [grade(s) for s in v['slots']] for a, v in r['arms'].items()}
        r['covered'] = {a: any(x['ts'] for x in labs) for a, labs in r['slot_labels'].items()}
        cal = calibration[r['did'], r['tid']]
        assert r['labels']['archive'] == cal['base'] and [l['ts'] for l in r['slot_labels']['archive']] == cal['flags']
    out = dict(dataset=ds, split='train', dialogues=len(source), turns=len(rows),
               followups=len(rows)-len(source), triggers=triggers, absolute={}, paired={}, calls={})
    out['invalid_reference_turns'] = sum(r['labels']['independent']['invalid_reference'] for r in rows)
    for a in arms:
        follow = [r for r in rows if r['tid']]
        out['absolute'][a] = dict(pool=metrics(rows, [r['labels'][a] for r in rows]),
            coverage=sum(r['covered'][a] for r in rows),
            followup_all_wrong=sum(not r['covered'][a] for r in follow),
            slots=[metrics(rows, [r['slot_labels'][a][k] for r in rows]) for k in range(7)])
        wrong_pairs = equal_wrong = 0
        for r in follow:
            bad = [s for s, label in zip(r['arms'][a]['slots'],r['slot_labels'][a]) if not label['ts']]
            sigs = [execute(ds, r['db'], s)[1] for s in bad]
            wrong_pairs += len(bad)*(len(bad)-1)//2
            equal_wrong += sum(sig == other and sig is not None for i,sig in enumerate(sigs) for other in sigs[:i])
        out['absolute'][a].update(followup_pairs=len(follow)*21, both_wrong_pairs=wrong_pairs,
                                  same_execution_wrong_pairs=equal_wrong)
    for a,b in [(a,'independent') for a in ARMS if a!='independent'] + [
        ('evo','m3'),('evo','m2'),('m1','x'),('m2','x'),('independent','archive')]:
        counts = paired_counts(rows,a,b)
        estimates = comparison(rows,a,b)
        out['paired'][a+'-'+b] = dict(counts=counts, ci_order=['QM-em','QM-ex','QM-ts','IM-em','IM-ex','IM-ts'],
            ci=estimates['ci'], db_im=estimates['db_im_net'],
            followup_ts=flips((r['labels'][a]['ts'],r['labels'][b]['ts']) for r in rows if r['tid']),
            coverage=flips((r['covered'][a],r['covered'][b]) for r in rows),
            selected_new_coverage=sum(r['covered'][a] and not r['covered'][b] and
                                      r['labels'][a]['ts'] and not r['labels'][b]['ts'] for r in rows),
            cases=[dict(did=r['did'],tid=r['tid'],db=r['db'],new=r['labels'][a]['ts'])
                   for r in rows if r['labels'][a]['ts']!=r['labels'][b]['ts']])
    out['first_matched_m2'] = []
    lookup = {(r['did'],r['tid']):r for r in rows}
    for did,tr in trajectories.items():
        identical_prefix = True
        for tid,turn in enumerate(tr['turns']):
            a,b = turn['m2'],turn['independent']
            for k,c in enumerate(a):
                if c['op'] != 'm2' or not identical_prefix:
                    continue
                assert tid and all(x['request']==y['request'] for j,(x,y) in enumerate(zip(a,b)) if j!=k)
                prev,cur = lookup[did,tid-1],lookup[did,tid]
                prior = tr['turns'][tid-1]['independent']
                def raw_ts(r,sql):
                    return scores['train',ds,r['db'],sql,r['gold']]['ts']
                donor = c['action']['donor']
                out['first_matched_m2'].append(dict(did=did,tid=tid,slot=k,donor=donor,
                    previous_recipient_ts=raw_ts(prev,prior[k]['sql']),
                    previous_donor_ts=raw_ts(prev,prior[donor]['sql']),
                    next_private_ts=raw_ts(cur,b[k]['sql']), next_m2_ts=raw_ts(cur,c['sql']),
                    private_selected_ts=cur['labels']['independent']['ts'], m2_selected_ts=cur['labels']['m2']['ts']))
            identical_prefix &= [x['request'] for x in a]==[x['request'] for x in b]
    union = set()
    for a, counts in requests.items():
        union.update(counts)
        total, finish = Counter(), Counter()
        for key, n in counts.items():
            packet = read(HERE/'requests'/ds/(key+'.json'))
            usage = packet['usage']
            finish[packet['finish']] += n
            for m in ('prompt_tokens','completion_tokens'):
                total[m] += n*usage[m]
        out['calls'][a] = dict(logical=sum(counts.values()), finish=finish, **total)
        assert sum(counts.values()) == 7*len(rows)
    out['unique_completed_requests']=len(union)
    out['physical_tokens']={key:sum(read(HERE/'requests'/ds/(fp+'.json'))['usage'][key] for fp in union)
                            for key in ('prompt_tokens','completion_tokens')}
    prefix = 'full_' if full else ''
    (HERE/f'{prefix}paired_{ds}.json').write_text(json.dumps(rows,ensure_ascii=False))
    (HERE/f'{prefix}report_{ds}.json').write_text(json.dumps(out,ensure_ascii=False,indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('dataset', choices=('sparc','cosql'))
    parser.add_argument('--full', action='store_true')
    args = parser.parse_args()
    evaluate(args.dataset, args.full)
