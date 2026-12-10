"""Select a submitted SQL from seven slots after one paired next-turn intervention."""
import json
import pickle
from selection import E, EXPS, H, read, select_rows, submit


def main():
    cache = pickle.loads((EXPS / 'e392_history_factorial/candidate_cache.pkl').read_bytes())
    systems = E.load_frozen()
    for ds in ('sparc', 'cosql'):
        cases = {c['did']: c for c in read(H / f'exposure_{ds}.json')['cases']}
        path = EXPS / 'e392_history_factorial' / f'dialogs_{ds}.jsonl'
        with path.open() as stream:
            dialogs = {d['did']: d for d in map(json.loads, stream) if d['did'] in cases}
        inputs, jobs = [], set()
        table = read(EXPS / 'e383_baseline_interface' / f'pool_{ds}_scoped_values.json')
        for index, row in enumerate(table):
            did, tid, db = row['did'], row['tid'], row['db']
            if did not in cases or tid > cases[did]['j'] + 1:
                continue
            traces = dialogs[did]['turns'][tid]['arms']['gated_sql_prev']['chains']
            raw = [tr['pred_sql'] for tr in traces]
            arms = {a: raw.copy() for a in ('archive_gate', 'before', 'after')}
            if tid == cases[did]['j'] + 1:
                for slot in cases[did]['slots']:
                    fork = read(H / 'forks' / f'{ds}-{did}-{slot}.json')
                    for arm in ('before','after'):
                        arms[arm][slot] = fork[arm]['sql']
            inputs.append((index, row, arms))
            jobs.update((ds, sql, row['gold'], db) for vals in arms.values() for sql in vals)
        rows = select_rows(ds, inputs, jobs, ('archive_gate', 'before', 'after'), cache, systems)
        expected = read(EXPS / 'e392_history_factorial' / f'selected_{ds}_gated_sql_prev.json')
        for (index, turn, _), row in zip(inputs, rows):
            if turn['tid'] == 0:
                previous = None
            saved = expected[index]
            assert (turn['did'],turn['tid']) == (saved['did'],saved['tid'])
            db = turn['db']
            path = H.parents[2]/'data'/ds/'database'/db/(db+'.sqlite')
            chosen,previous,_ = submit(turn['q'],saved['sql'],path,previous)
            assert row['arms']['archive_gate']['chosen'] == chosen
        targets = [r for r in rows if r['tid'] == cases[r['did']]['j'] + 1]
        assert len(targets) == len(cases)
        for row in targets:
            row['affected'] = cases[row['did']]['slots']
        (H / f'fork_pool_{ds}.json').write_text(json.dumps(targets, ensure_ascii=False))


if __name__ == '__main__':
    main()
