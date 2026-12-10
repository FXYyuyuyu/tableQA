"""Measure the headroom and diversity cost of P2 on the frozen routing surface."""
from collections import Counter

from common480 import DATASETS, HERE, RECEIVER, read, write
from common479 import mirror


def measure(ds):
    rows = {(r['did'],r['tid']):r for r in mirror(ds)}
    counters = Counter()
    for r in rows.values():
        if r['tid'] and r['correct'][RECEIVER] and sum(r['correct']) == 1:
            counters['archive_P2_unique_followups'] += 1
    for d in read(HERE/f'plan_{ds}.json')['dialogues']:
        for g in d['turns']:
            r = rows[d['did'],g['tid']]
            counters['triggers'] += 1
            flags = r['correct']
            counters['archive_winner_correct'] += r['labels']['ts']
            counters['archive_P2_correct'] += flags[RECEIVER]
            counters['archive_P2_unique'] += flags[RECEIVER] and sum(flags) == 1
            counters['archive_pool_all_wrong'] += not any(flags)
            counters['archive_missed_covered'] += any(flags) and not r['labels']['ts']
            counters['archive_missed_covered_among_two'] += (not r['labels']['ts']
                and any(flags[k] for grp in g['groups'] for k in grp))
            if g['prior']:
                prior = rows[d['did'],g['tid']-1]['correct']
                counters['prior_packets'] += 1
                counters['prior_representative_repaired_ts'] += prior[g['prior'][0]]
    write(HERE/f'exposure_{ds}.json',counters)
    print(ds,dict(counters))


if __name__ == '__main__':
    for ds in DATASETS:
        measure(ds)
