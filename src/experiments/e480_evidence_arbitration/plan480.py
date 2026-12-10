"""Freeze exposure for every follow-up before examining new model outputs."""
from collections import Counter

from common480 import DATASETS, HERE, chains, gate, old_ids, operations, previous_group, snapshots, sqls, write


def plan(ds):
    old = old_ids(ds)
    dialogs, total, operations_count = [], Counter(), Counter()
    for d in snapshots(ds):
        did, db = d['did'], d['db']
        traces = [chains(t) for t in d['turns']]
        pools = list(map(sqls, traces))
        turns = []
        for tid in range(1, len(traces)):
            total['followups'] += 1
            ranked = gate(ds, db, pools[tid])
            if not ranked:
                continue
            tags = operations(traces[tid])
            operations_count['/'.join(tag or '?' for tag in tags)] += 1
            total['six_gate'] += 1
            if tags == ['SCRATCH', 'SCRATCH']:
                total['blocked_both_scratch'] += 1
                continue
            prior = previous_group(ds, db, pools[tid-1])
            turns.append(dict(tid=tid, groups=ranked[:2], prior=prior, tags=tags))
            total['gates'] += 1
            total['prior_gates'] += bool(prior)
            total['interior'] += tid < len(traces) - 1
            total['interior_with_prior'] += bool(prior) and tid < len(traces)-1
        if turns:
            total['suffix_turns'] += len(traces) - turns[0]['tid']
            total['new_dialogues'] += did not in old
            dialogs.append(dict(did=did, db=db, length=len(traces), turns=turns, previously_called=did in old))
    total['dialogues'] = len(dialogs)
    write(HERE/f'plan_{ds}.json', dict(total=total, tags=operations_count, dialogues=dialogs))
    print(ds, dict(total), flush=True)


if __name__ == '__main__':
    for ds in DATASETS:
        plan(ds)
