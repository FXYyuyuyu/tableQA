"""Blind pair retrieval on e548b public prefixes. Run from repository root."""
import sys
import sqlite3
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / 'e548b_public_context'
sys.path.insert(0, str(OLD))
import retrieve as r
from mtsql.common import db_path


def execute(db, sql):
    deadline = time.monotonic() + 3
    db.set_progress_handler(lambda: time.monotonic() > deadline, 10000)
    cursor = db.execute(sql)
    rows = cursor.fetchmany(50001)
    if len(rows) > 50000:
        raise ValueError('too many rows')
    # Reject differences explained by a permutation of output columns.
    return len(cursor.description), Counter(tuple(sorted(row, key=repr)) for row in rows)


def check(example):
    path = Path(db_path('sparc', example['db']))
    if not path.exists():
        return 'missing_db'
    db = sqlite3.connect(path.as_uri() + '?mode=ro', uri=True)
    try:
        db.execute('pragma query_only = on')
        results = {}
        for key in ('prev_sql', 'gold', 'model_sql'):
            try:
                results[key] = execute(db, example[key])
            except (sqlite3.Error, sqlite3.Warning, ValueError) as err:
                if 'interrupted' in str(err) or isinstance(err, ValueError):
                    return 'budget'
                return key + '_failed'
        if results['gold'] == results['model_sql']:
            return 'equivalent_or_reordered'
        if not all(r.shape(example[k]) for k in results):
            return 'unsupported_shape'
        if r.shape(example['gold']) == r.shape(example['model_sql']):
            return 'same_shape'
        return 'usable'
    finally:
        db.close()


def audit_bank():
    statuses = {}
    for i, example in enumerate(r.bank):
        if example['src'] != 'reverse':
            continue
        assert all(example[k] for k in ['prev_q','prev_sql','cur_q','model_sc','model_sql','sc','gold'])
        statuses[str(i)] = check(example)
    print('bank', Counter(statuses.values()), flush=True)
    r.g.write(HERE / 'bank.json', statuses)
    return statuses


def sides(previous, left, right, axes):
    return tuple(r.pattern(previous, side, axes) for side in (left, right))


def retrieve(qs, previous, options, statuses):
    anchors = sorted(r._toks(' '.join(qs[:-2])) & r._toks(previous.replace('_',' ')))
    context = ' '.join([*anchors, *qs[-2:]])
    order = r.lexical(context)
    before = r.shape(previous)
    left, right = map(r.shape, options)
    axes = sorted(k for k in left.keys() & right.keys() if left[k] != right[k])
    current = sides(before, left, right, axes)
    def lexical_score(i):
        return .5*r.jac(r._toks(context), r.bank[i]['_t']) + .3*r.jac(r._toks(qs[-1]), r.features(i)[2])
    def old_score(i):
        p, gold, _ = r.features(i)
        transition = r.pattern(p, gold, axes)
        return lexical_score(i) + .2*max(r.jac(transition, side) for side in current)
    pool = order[3:32]
    baseline = max(pool, key=old_score) if axes else order[3]
    valid = [i for i in pool if statuses.get(str(i)) == 'usable']
    contested = [k for k in axes if before and len(set(map(frozenset, sides(before,left,right,[k])))) == 2]
    targets = sides(before, left, right, contested)
    matches = []
    for i in valid:
        p, gold, _ = r.features(i)
        negative = r.shape(r.bank[i]['model_sql'])
        positive_side, negative_side = sides(p, gold, negative, contested)
        for a,b in (targets, targets[::-1]):
            # A shared axis must distinguish the two transitions in the same orientation.
            def component(pattern, key):
                return {v for v in pattern if v[0] == key}
            aligned = [k for k in contested if component(a,k)==component(positive_side,k)
                       and component(b,k)==component(negative_side,k)]
            if aligned:
                pair = min(r.jac(a, positive_side), r.jac(b, negative_side))
                matches.append(dict(index=i, aligned=aligned, pair=pair, score=lexical_score(i)+.2*pair))
    best = max(matches, key=lambda x:x['score'], default=None)
    selected = best['index'] if best else baseline
    return dict(old=order[:3]+[baseline], selected=order[:3]+[selected], axes=axes,
                contested=contested, valid=len(valid), match=best, changed=selected!=baseline)


def audit_dev(ds, statuses):
    calls = r.g.read(OLD / f'calls3_{ds}.json')
    plans = r.g.read(HERE.parent / 'e546_public_p7' / f'plan_dev_{ds}.json')
    questions = {}
    for row in r.g.read(HERE.parent / 'e273_select_train' / f'cache_dev_e335ng_{ds[0]}.json'):
        questions.setdefault(row['did'], []).append(row['q'])
    audit = {}
    for key, call in calls.items():
        did, t = key.split('.')
        item = call['witness']
        options = plans[did]['sites'][t]['options']
        result = retrieve(questions[did][:int(t)+1], item['previous'], options, statuses)
        assert result['old'] == item['selected'], key
        audit[key] = result
    r.g.write(HERE / f'blind_{ds}.json', audit)
    print(ds,len(calls), {k:sum(bool(v[k]) for v in audit.values()) for k in next(iter(audit.values()))},flush=True)

if __name__ == '__main__':
    statuses = audit_bank()
    for ds in ('sparc','cosql'):
        audit_dev(ds, statuses)
