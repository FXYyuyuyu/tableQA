"""Check how often native production offers the receiver actionable evidence."""
from collections import Counter, defaultdict
import sys

from run543 import EXPS, HERE, read, write
from evidence543 import current_packet, has_binding, historical_packet, source_cards


def run(ds):
    ids = set(read(HERE / f'plan_{ds}.json')['ids'])
    legacy = read(EXPS / 'e523_compact_roster' / f'rows_full_{ds}.json')
    rows = defaultdict(list)
    for r in legacy:
        if r['did'] in ids:
            rows[r['did']].append(r)
    counts = defaultdict(Counter)
    opportunity = defaultdict(set)
    with (EXPS / 'e392_history_factorial' / f'dialogs_{ds}.jsonl').open() as stream:
        for d in map(__import__('json').loads, stream):
            did, db = d['did'], d['db']
            if did not in ids:
                continue
            previous = None
            wrong_first = next((t for t,r in enumerate(rows[did]) if not r['arms']['P167']['label']['ts']), None)
            for t, turn in enumerate(d['turns']):
                native = turn['arms']['independent']['chains']
                q = native[0]['question']
                ref = rows[did][t]['arms']['P167']
                cards = [source_cards(ds, db, native[k]['pred_sql'], q, t, f'P{k+1}',
                                      native[k]['response']) for k in (0,5,6)]
                donor_cards = [cards[0], cards[2]]
                current = current_packet(donor_cards)
                h = historical_packet(q, previous[1], [previous[0], previous[2]], donor_cards) if previous else None
                for kind, packet in (('current',current), ('history',h)):
                    if packet is None:
                        continue
                    missing = not has_binding(ds,db,native[5]['pred_sql'],packet)
                    for bucket in (kind,kind+'/'+packet['kind']):
                        counts[bucket].update(fired=1, lacks_component=int(missing),
                                              P6_wrong=int(not ref['ok'][1]),
                                              submission_wrong=int(not ref['label']['ts']),
                                              new_cover_needed=int(not any(ref['ok'])),
                                              best_case=int(missing and not ref['ok'][1] and not ref['label']['ts']))
                    if wrong_first is not None and t <= wrong_first and missing:
                        opportunity[kind].add(did)
                previous = cards
    write(HERE / f'archive_audit_{ds}.json', dict(counts=counts,
          before_or_on_first_error={k:sorted(v,key=int) for k,v in opportunity.items()}))
    print(ds, dict(counts), {k:len(v) for k,v in opportunity.items()}, flush=True)

if __name__ == '__main__':
    run(sys.argv[1])
