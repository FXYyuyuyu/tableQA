"""Score equal-slot pools, with and without the e422 submission rule."""
from collections import Counter, defaultdict
import importlib.util
from pathlib import Path
import sys

OUT = Path(__file__).resolve().parent
EXPS = OUT.parent
sys.path.insert(0, str(EXPS / 'e422_observed_exclusion'))
from guard import submit
sys.path.insert(0, str(EXPS / 'e418_exclusion'))
from run import ROOT, read, rows, write

spec = importlib.util.spec_from_file_location('exclusion_scores', EXPS / 'e418_exclusion/score.py')
scoring = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scoring)


def key(row):
    return row['did'], row['tid'], row['db']


def summary(packets, reference, arm):
    groups, events = defaultdict(list), {}
    for r in packets:
        before = r['arms'][reference]
        groups[r['did']].append(dict(r, labels=before))
        events[r['did'], r['tid']] = dict(scores={arm: r['arms'][arm]})
    return scoring.summarize(groups, events, arm)


def one_error(dialogues):
    counts = Counter()
    locations = defaultdict(Counter)
    for group in dialogues.values():
        errors = [r for r in group if not r['arms']['typed_select_guard']['ts']]
        counts['total_dialogues'] += 1
        if not errors:
            counts['correct_dialogues'] += 1
            continue
        if len(errors) > 1:
            counts['multiple_errors'] += 1
            continue
        counts['one_error'] += 1
        r = errors[0]
        cell = ('first' if not r['tid'] else 'followup') + ('_covered' if r['covered']['typed_select'] else '_missing')
        locations[cell]['dialogues'] += 1
        locations[cell]['sc7_covers'] += int(r['sc7_covers'])
        locations[cell]['sample0_correct'] += int(r['sample0_correct'])
    assert counts['total_dialogues'] == counts['correct_dialogues'] + counts['multiple_errors'] + counts['one_error']
    return dict(counts=counts, cells=locations)


def evaluate(ds):
    paired = read(OUT / 'evaluation' / f'paired_{ds}.json')
    six_dir = EXPS / 'e424_chain_contribution/evaluation'
    six = read(six_dir / f'paired_{ds}.json')
    six_sql = (six_dir / f'pred_{ds}_without_p2.sql').read_text().splitlines()
    sample = read(EXPS / 'e396_dev_history/sampling' / f'paired_{ds}.json')
    baseline = read(EXPS / 'e422_observed_exclusion' / f'paired_dev_{ds}.json')
    inputs = list(rows('dev', ds))
    assert len(inputs) == len(six) == len(paired) == len(sample) == len(baseline)
    modes = ['typed_select', 'sample_p1', 'copy_p1', 'without_p2']
    states, by_dialogue, packets = {}, defaultdict(list), []
    line = 0
    for inp, full, removed, sampled, guarded in zip(inputs, paired, six, sample, baseline):
        assert key(inp) == key(full) == key(removed) == key(sampled) == key(guarded)
        did, tid, db = key(inp)
        if not tid and line:
            assert not six_sql[line]
            line += 1
        arms = full['arms']
        arms['without_p2'] = dict(removed['arms']['without_p2'], sql=six_sql[line])
        line += 1
        slots = arms['typed_select']['slots']
        sc = sampled['arms']['sc7']['slots']
        assert slots == sampled['arms']['reference7']['slots']
        assert arms['copy_p1']['slots'] == [slots[0], slots[0], *slots[2:]]
        assert arms['sample_p1']['slots'] == [slots[0], sc[0], *slots[2:]]
        packet = dict(did=did, tid=tid, db=db, covered={}, arms={}, decision={}, sc7_covers=any(sc), sample0_correct=sc[0])
        for mode in modes:
            arm = arms[mode]
            sql, state, reason = submit(inp['q'], arm['sql'], ROOT/'data'/ds/'database'/db/(db+'.sqlite'),
                                        states.get((did, mode)))
            states[did, mode] = state
            if sql == arm['sql']:
                checked = arm['final']
            elif sql == guarded['sql']:
                checked = guarded['after']
            else:
                checked = scoring.label('dev', ds, db, sql, inp['gold'])
            if mode == 'typed_select':
                assert arm['sql'] == inp['sql'] and sql == guarded['sql'] and checked == guarded['after']
            packet['decision'][mode] = reason
            packet['covered'][mode] = any(arm['slots'])
            packet['arms'][mode] = arm['final']
            packet['arms'][mode + '_guard'] = checked
        by_dialogue[did].append(packet)
        packets.append(packet)
    assert line == len(six_sql)
    out = dict(one_error=one_error(by_dialogue), arms={})
    for mode in modes:
        flags = [r['covered'][mode] for r in packets]
        out['arms'][mode] = dict(covered=sum(flags), turns=len(flags),
             coverage_wins=sum(f and not r['covered']['typed_select'] for f, r in zip(flags, packets)),
             coverage_losses=sum(not f and r['covered']['typed_select'] for f, r in zip(flags, packets)),
             raw=summary(packets, 'typed_select', mode),
             guard=summary(packets, 'typed_select_guard', mode + '_guard'))
    out['sample_vs_copy_guard'] = summary(packets, 'copy_p1_guard', 'sample_p1_guard')
    write(OUT / f'paired_{ds}.json', packets)
    return out


if __name__ == '__main__':
    write(OUT / 'report.json', {ds: evaluate(ds) for ds in ('sparc', 'cosql')})
