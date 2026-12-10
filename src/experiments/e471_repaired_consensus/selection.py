"""Evaluate the seven real next-turn candidates with the frozen train selector."""
import json
import pickle
import sys
from functools import partial
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

H = Path(__file__).resolve().parent
EXPS = H.parent
SUBMISSION = '--submission' in sys.argv
sys.path.insert(0, str(EXPS / 'e392_history_factorial'))
from evaluate_full import E, V
sys.path.insert(0, str(EXPS / 'e422_observed_exclusion'))
from guard import submit


def read(path):
    return json.loads(path.read_text())


def select_rows(ds, inputs, jobs, arms, cache, systems, canon=None, *, resolve=None):
    missing = sorted(jobs - cache.keys())
    if missing:
        with ProcessPoolExecutor(6, initializer=E.B.init_worker) as pool:
            new = dict(pool.map(E.job_worker, missing, chunksize=2))
        errors = [(key, p['error']) for key, p in new.items() if p['error']]
        assert not errors, errors[:2]
        cache.update(new)

    system = systems[ds]['S']
    outputs = [dict(did=t['did'], tid=t['tid'], db=t['db'], q=t['q'], gold=t['gold'], arms={})
               for _, t, _ in inputs]
    for arm in arms:
        rows = []
        for _, turn, sequences in inputs:
            candidates = []
            for slot, raw in enumerate(sequences[arm]):
                packet = cache[ds, raw, turn['gold'], turn['db']]['value']
                for sql, execution in packet['executions'].items():
                    system._E[turn['db'], sql] = execution
                candidates.append(dict(slot=slot, raw=raw, sql=packet['sql'], r4=packet['r4']))
            rows.append(dict(turn, cands=candidates))

        system.set_ctx(rows)
        selector = V.C.Selector(system)
        resolve_arm = partial(resolve, arm) if resolve is not None else None
        for (index, _, _), row, output in zip(inputs, rows, outputs):
            if row['tid'] == 0:
                state = None
            selector.index = index  # The frozen perturbation seeds use the full train row index.
            candidate = selector.choose(row, resolve=resolve_arm) if resolve_arm else selector.choose(row)
            db = row['db']
            database = H.parents[2] / 'data' / ds / 'database' / db / (db + '.sqlite')
            chosen, state, _ = submit(row['q'], candidate['sql'], database, state)
            if arm == 'archive':
                assert chosen == canon[index]['sql'], (ds, index, row['did'], row['tid'])
            output['arms'][arm] = dict(chosen=chosen, slots=[c['sql'] for c in row['cands']])
    return outputs


def main(submission=False):
    prefix = 'semantic_' if submission else ''
    archive = EXPS / 'e392_history_factorial'
    cache = pickle.loads((archive / 'candidate_cache.pkl').read_bytes())
    systems = E.load_frozen()
    arms = ['archive','native','own','minor_only','gated','rawgate','dissent','force']
    if submission:
        arms += ['semantic_minor','semantic_force']
    for ds in ('sparc','cosql'):
        panel = {x['did'] for x in read(H / f'{prefix}panel_{ds}.json')}
        with (archive / f'dialogs_{ds}.jsonl').open() as stream:
            histories = {r['did']:r for r in map(json.loads, stream) if r['did'] in panel}
        table = read(EXPS / 'e383_baseline_interface' / f'pool_{ds}_scoped_values.json')
        canon = read(EXPS / 'e422_observed_exclusion' / f'paired_train_{ds}.json')
        inputs, jobs = [], set()
        for index, row in enumerate(table):
            did, tid, db = row['did'], row['tid'], row['db']
            if did not in panel:
                continue
            traces = histories[did]['turns'][tid]['arms']['independent']['chains']
            raw = [t['pred_sql'] for t in traces]
            sequences = {arm:raw for arm in arms}
            if tid == 1:
                slots = [read(H / (prefix + 'slots') / f'{ds}-{did}-{k}.json') for k in range(7)]
                for arm in arms[1:]:
                    sequences[arm] = [s[arm]['sql'] for s in slots]
            inputs.append((index, row, sequences))
            jobs.update((ds,sql,row['gold'],db) for seq in sequences.values() for sql in seq)
        outputs = select_rows(ds, inputs, jobs, arms, cache, systems, canon)
        (H / f'{prefix}pool_{ds}.json').write_text(json.dumps(outputs,ensure_ascii=False))


if __name__ == '__main__':
    main(SUBMISSION)
