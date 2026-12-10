from collections import Counter, defaultdict
from pathlib import Path
import sys
from guard import submit

OUT = Path(__file__).resolve().parent
EXPS = OUT.parent
sys.path.insert(0, str(EXPS/'e418_exclusion'))
from run import rows, read, write, ROOT
sys.path.insert(0, str(EXPS/'e418_exclusion'))
from score import summarize


def replay(ds, inputs, previous_run):
    assert len(inputs) == len(previous_run)
    groups, relative = defaultdict(list), defaultdict(list)
    states, events, compared = {}, {}, {}
    decisions = Counter()
    output = []
    for row, old in zip(inputs, previous_run):
        did, tid, db = row['did'], row['tid'], row['db']
        assert (did, tid, db) == (old['did'], old['tid'], old['db'])
        db_path = ROOT/'data'/ds/'database'/db/(db+'.sqlite')
        sql, state, reason = submit(row['q'], row['sql'], db_path, states.get(did))
        states[did] = state
        decisions[reason] += 1
        chosen = row['labels']
        if state is not None:
            assert old['changed'] and old['sql'] == sql
            chosen = old['after']
            events[did,tid] = {'scores':{'guard':chosen}}
        compared[did,tid] = {'scores':{'guard':chosen}}
        groups[did].append(row)
        relative[did].append(dict(row, labels=old['after']))
        output.append(dict(did=did, tid=tid, db=db, sql=sql, reason=reason, before=row['labels'], after=chosen))
    return dict(counts=decisions, versus_base=summarize(groups,events,'guard'),
                versus_e421=summarize(relative,compared,'guard')),output


if __name__=='__main__':
    report = {}
    for split in ('train','dev','transfer'):
        report[split] = {}
        for ds in ('sparc','cosql'):
            inputs = (read(EXPS/'e420_exclusion_transfer'/f'paired_{ds}.json') if split=='transfer'
                      else list(rows(split,ds)))
            old = read(EXPS/'e421_exclusion_history'/f'paired_{split}_{ds}_carry.json')
            score, output = replay(ds,inputs,old)
            report[split][ds] = score
            write(OUT/f'paired_{split}_{ds}.json',output)
            print(split,ds,score['counts'],score['versus_base']['score'],flush=True)
    write(OUT/'report.json',report)
