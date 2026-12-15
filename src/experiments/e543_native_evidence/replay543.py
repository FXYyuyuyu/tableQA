"""Use the same binding witness for every pool, without editing its SQL."""
from collections import defaultdict
import sys

from run543 import ARMS, HERE, read, write
from evidence543 import bound, execute, has_binding, key, simple_filters

DS = sys.argv[1]
from score543 import count_pairs


def frame(tree):
    # The only change allowed here is one top-level WHERE predicate.
    other = tree.copy()
    other.set('where', None)
    return key(other)


def differing_equality(current, candidate, item):
    if frame(current) != frame(candidate):
        return False
    before = {key(p) for _, p in simple_filters(current)}
    after = {key(p) for _, p in simple_filters(candidate)}
    before_where, after_where = current.args.get('where'), candidate.args.get('where')
    from e477_components import predicates
    if before != {key(p) for p in predicates(current)} or after != {key(p) for p in predicates(candidate)}:
        return False
    if len(after - before) != 1 or len(before - after) > 1:
        return False
    if before - after:
        old = next(p for _, p in simple_filters(current) if key(p) in before - after)
        if key(old.left) not in item['fields'] or old.key != 'eq':
            return False
    return key(before_where) != key(after_where)


def select(db, pool, item):
    if not item or item['kind'] != 'value' or has_binding(DS, db, pool['chosen'], item):
        return None
    original = bound(DS, db, pool['chosen'])
    status, reference, _ = execute(DS, db, pool['chosen'])
    if original is None or status not in ('ok', 'empty'):
        return None
    alternatives = {}
    for j, sql in enumerate(pool['slots']):
        if not has_binding(DS, db, sql, item):
            continue
        proposed = bound(DS, db, sql)
        if not differing_equality(original, proposed, item):
            continue
        act, signature, _ = execute(DS, db, sql)
        if act == 'ok' and signature != reference:
            alternatives.setdefault(signature, j)
    return next(iter(alternatives.values())) if len(alternatives) == 1 else None


def run(ds):
    rows = read(HERE / f'rows_{ds}.json')
    seen = defaultdict(list)
    events = []
    for row in rows:
        arms = row['arms']
        item = row['cards']['current']
        for arm in ARMS:
            base = arms[arm]
            slot = select(row['db'], base, item)
            replayed = dict(base)
            if slot is not None:
                replayed['chosen'] = base['slots'][slot]
                replayed['label'] = dict(base['label'], ts=base['ok'][slot])
                events.append(dict(did=row['did'], tid=row['tid'], arm=arm, evidence=item,
                                   before=base['label']['ts'], after=base['ok'][slot]))
            arms[f'{arm}_checked'] = replayed
        seen[row['did']].append(row)
    comparisons = [(f'{a}_checked', a) for a in ARMS]
    comparisons += [('current_peer_checked', 'current_text_checked'),
                    ('history_peer_checked', 'history_own_checked')]
    write(HERE / f'replay_{ds}.json', dict(events=events, comparisons={
        f'{new}-{base}': count_pairs(seen, new, base) for new, base in comparisons
    }))


if __name__ == '__main__':
    run(DS)
