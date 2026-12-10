import hashlib
import json
from collections import Counter
from policy import HERE, EXPS, execute, route


def archive(ds):
    with (EXPS / 'e392_history_factorial' / f'dialogs_{ds}.jsonl').open() as stream:
        yield from map(json.loads, stream)


def prepare(ds):
    dialogs = []
    counts = Counter()
    for d in archive(ds):
        if len(d['turns']) >= 2:
            dialogs.append((d['did'], d['db']))
        for t in d['turns'][:-1]:
            sqls = [c['pred_sql'] for c in t['arms']['independent']['chains']]
            actions = route(sqls, [execute(ds, d['db'], s) for s in sqls])
            counts['transitions'] += 1
            counts['both'] += len(actions) == 2
            for a in actions.values():
                counts[a['role']] += 1
                if a['role'] == 'receive':
                    counts[a['reason']] += 1
                    counts['runner'] += a['runner']
    seen, ids = set(), []
    for did, db in sorted(dialogs, key=lambda d: hashlib.sha256(f'e476/{ds}/{d[0]}'.encode()).digest()):
        if db not in seen:
            seen.add(db)
            ids.append(did)
            if len(ids) == 24:
                break
    assert len(ids) == 24
    return dict(ids=ids, census=counts)


if __name__ == '__main__':
    (HERE / 'panels.json').write_text(json.dumps({ds: prepare(ds) for ds in ('sparc', 'cosql')}, indent=2))
