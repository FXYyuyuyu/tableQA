from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import importlib.util
import subprocess
import sys

from generate import EXPS, OUT, REFER, ROOT, SETS, read, write

spec = importlib.util.spec_from_file_location('exclusion_scores', EXPS / 'e418_exclusion/score.py')
scoring = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scoring)
SUITES = EXPS / 'e278_train_testsuite'


@lru_cache(None)
def suite(db):
    paths = sorted((SUITES / 'suite_train' / db).glob('*.sqlite'))
    if not paths:
        paths = sorted((OUT / 'suite_extra' / db).glob('*.sqlite'))
    assert len(paths) == 40, db
    return paths


def complete_suites(folder):
    dbs = {r['db'] for ds in SETS for r in read(folder / f'panel_{ds}.json')}
    missing = sorted(db for db in dbs if not (SUITES / 'suite_train' / db).is_dir()
                     and len(list((OUT / 'suite_extra' / db).glob('*.sqlite'))) != 40)
    if missing:
        subprocess.run([sys.executable, str(SUITES/'gen.py'), 'train', '40',
                        str(OUT/'suite_extra'), ','.join(missing)], check=True)
    for db in dbs:
        suite(db)


@lru_cache(None)
def checked_label(ds, db, sql, gold):
    from bounded_match import compare_pair
    lab = dict(scoring.label('train', ds, db, sql, gold))
    if lab['ex']:
        pred, ref = map(scoring.train_eval.normalize, (sql, gold))
        for path in suite(db):
            match = compare_pair(path, pred, ref, 'order by' in ref.lower())
            if match is None:
                raise RuntimeError(f'Unresolved execution on {path}')
            if not match:
                lab['ts'] = False
                break
        else:
            lab['ts'] = True
    return lab


def assess(job):
    ds, d, tid, gold, folder, arms = job
    did, db = d['did'], d['db']
    row = dict(did=did, tid=tid, db=db, refer=d['refer'], lexical=bool(REFER.search(d['qs'][tid])),
               scores={}, calls={})
    for arm in arms:
        name = 'plain' if tid == 0 else arm
        packet = read(folder / 'answers' / f'{ds}-{did}-{tid}-{name}.json')
        row['scores'][arm] = checked_label(ds, db, packet['sql'], gold)
        if tid > 0 or arm == 'plain':
            row['calls'][arm] = {k: packet['usage'][k] for k in ('prompt_tokens', 'completion_tokens')}
    row['labels'] = row['scores']['plain']
    return row


def summarize(packets, arms):
    groups, events, usage = defaultdict(list), {}, Counter()
    for row in packets:
        groups[row['did']].append(row)
        events[row['did'], row['tid']] = dict(scores=row['scores'])
        for call in row['calls'].values():
            usage.update(call)
            usage['requests'] += 1
    result = dict(dialogues=len(groups), databases=len({r['db'] for r in packets}), turns=len(packets), usage=usage)
    for arm in arms:
        result[arm] = scoring.summarize(groups, events, arm)
    if 'metadata' in arms:
        shown = {did: [dict(r, labels=r['scores']['feedback']) for r in g] for did, g in groups.items()}
        result['metadata_vs_feedback'] = scoring.summarize(shown, events, 'metadata')
    return result


def run(folder=OUT, arms=('plain', 'feedback')):
    complete_suites(folder)
    results = {}
    for ds in SETS:
        dataset = read(ROOT / 'data' / ds / 'train.json')
        jobs = []
        for d in read(folder / f'panel_{ds}.json'):
            raw = dataset[d['did']]
            assert raw['database_id'] == d['db'] and d['qs'] == [t['utterance'] for t in raw['interaction']]
            for j, turn in enumerate(raw['interaction']):
                jobs.append((ds, d, j, turn['query'], folder, arms))
        with ProcessPoolExecutor(8) as pool:
            packets = list(pool.map(assess, jobs))
        write(folder / f'paired_{ds}.json', packets)
        results[ds] = dict(all=summarize(packets, arms),
                           with_reference_word=summarize([r for r in packets if r['refer']], arms),
                           without_reference_word=summarize([r for r in packets if not r['refer']], arms))
        print(ds, results[ds]['all']['feedback']['counts'], flush=True)
    write(folder / 'report.json', results)


if __name__ == '__main__':
    run()
