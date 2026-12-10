from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import sys

import numpy as np
from trial import EXPS, OUT, ROOT, SETS, key, normalized, read, write

sys.path.insert(0, str(EXPS / 'e350_normalized_history'))
from bounded_match import compare_pair
from eval.exec_eval import postprocess, remove_distinct

ARMS = ('masked', 'direct', 'scope')


@lru_cache(None)
def label(db, sql, gold):
    original = ROOT / 'data/sparc/database' / db / (db+'.sqlite')
    extra = sorted((EXPS / 'e278_train_testsuite/suite_train' / db).glob('*.sqlite'))
    reference = remove_distinct(postprocess(gold))
    if not sql:
        return False
    proposed = remove_distinct(postprocess(sql))
    ordered = 'order by' in reference.lower()
    result = compare_pair(original, proposed, reference, ordered)
    assert result is not None, (db, gold)
    return result and all(compare_pair(p, proposed, reference, ordered) is not False for p in extra)


def endpoint(job):
    ds, i, j, db, question, gold = job
    result = {}
    for arm in ARMS:
        name = key(ds,db,normalized(question)) if arm=='masked' else f'{ds}-{i}-{j}-{arm}'
        sql = read(OUT / 'answers' / (name+'.json'))['sql']
        result[arm] = label(db, sql, gold)
    return (i,j), result


def paired_summary(cases, labels):
    comparisons, by_db = [], defaultdict(list)
    unique = {}
    for p in cases:
        endpoints = [labels[tuple(e)] for e in p['ends']]
        unique.update((tuple(k),r) for k,r in zip(p['ends'],endpoints))
        result = {arm: all(r[arm] for r in endpoints) for arm in ARMS}
        p['both_correct'] = result
        comparisons.append(result)
        by_db[p['db']].append(result)
    delta = lambda r: int(r['scope']) - int(r['direct'])
    changes = [delta(r) for r in comparisons]
    by_database = {db:sum(map(delta,g)) for db,g in by_db.items()}
    sizes = np.array([len(g) for g in by_db.values()])
    weights = np.random.default_rng(415).multinomial(len(sizes),[1/len(sizes)]*len(sizes),size=10000)
    boot = 100*(weights @ np.array(list(by_database.values())))/(weights @ sizes)
    return dict(pairs=len(cases), endpoints=len(unique), databases=len(sizes),
                both_correct={a:sum(r[a] for r in comparisons) for a in ARMS},
                endpoint_correct={a:sum(r[a] for r in unique.values()) for a in ARMS},
                wins=changes.count(1), losses=changes.count(-1), db_pair_net=by_database,
                paired_ci_pp=np.percentile(boot,[2.5,97.5]).tolist(),
                db_with_extra_instances=sum(any((EXPS / 'e278_train_testsuite/suite_train' / db).glob('*.sqlite')) for db in by_db))


def main():
    report = {}
    for ds in SETS:
        pairs = read(OUT/f'pairs_{ds}.json')
        dialogs = read(ROOT/'data'/ds/'train.json')
        jobs = []
        for i,j in sorted({tuple(k) for r in pairs for k in r['ends']}):
            d = dialogs[i]
            t = d['interaction'][j]
            jobs.append((ds,i,j,d['database_id'],t['utterance'],t['query']))
        with ProcessPoolExecutor(8) as pool:
            labels = dict(pool.map(endpoint,jobs))
        report[ds] = {kind: paired_summary([r for r in pairs if r['kind']==kind],labels) for kind in ('different','same')}
        write(OUT/f'labels_{ds}.json',[dict(did=i,tid=j,labels=r) for (i,j),r in labels.items()])
        write(OUT/f'scored_pairs_{ds}.json',pairs)
        print(ds,report[ds],flush=True)
    records = [read(p) for p in (OUT/'answers').glob('*.json')]
    report['usage'] = dict(calls=len(records), parsed=sum(bool(r['sql']) for r in records),
                           tokens={k:sum(r['usage'][k] for r in records) for k in ('prompt_tokens','completion_tokens')})
    write(OUT/'report.json',report)


if __name__=='__main__':
    main()
