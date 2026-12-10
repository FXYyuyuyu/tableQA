"""Score the same paired predictions before and after current-turn candidate repair."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'e471_repaired_consensus'))
from score_trial import read, score_job


def summarize(rows):
    stats = {'chain_turns': len(rows), 'changed_prompts': sum(r['prompt_changed'] for r in rows)}
    for stage in ('generated', 'candidate'):
        pairs = [(r['own'][stage + '_ts'], r['native'][stage + '_ts']) for r in rows]
        stats[stage] = dict(own=sum(a for a, b in pairs), native=sum(b for a, b in pairs),
                            wins=sum(a > b for a, b in pairs), losses=sum(a < b for a, b in pairs))
    stats['candidate_repair_edits'] = {
        arm: sum(r[arm]['generated_sql'] != r[arm]['candidate_sql'] for r in rows)
        for arm in ('native', 'own')
    }
    return stats


def main():
    report = {}
    for ds in ('sparc', 'cosql'):
        scored = {(r['did'], r['tid']): r for r in read(HERE / f'paired_{ds}.json')}
        pairs = []
        jobs = set()
        for task in read(HERE / f'exposures_{ds}.json'):
            did, slot = task['did'], task['slot']
            traces = {arm: read(HERE / 'suffixes' / f'{ds}-{did}-{slot}-{arm}.json')
                      for arm in ('own', 'native')}
            assert len(traces['own']) == len(traces['native'])
            for own, native in zip(traces['own'], traces['native']):
                assert own['tid'] == native['tid']
                r = scored[did, own['tid']]
                row = dict(did=did, tid=r['tid'], slot=slot + 1, db=r['db'], gold=r['gold'],
                           prompt_changed=own['request'] != native['request'])
                for arm, pred in [('own', own), ('native', native)]:
                    generated, candidate = pred['raw'], r['arms'][arm]['slots'][slot]
                    row[arm] = dict(generated_sql=generated, candidate_sql=candidate,
                                    candidate_ts=r['flags'][arm][slot])
                    jobs.add(('train', ds, r['db'], generated, r['gold']))
                pairs.append(row)
        with ProcessPoolExecutor(6) as workers:
            labels = dict(workers.map(score_job, sorted(jobs), chunksize=2))
        for r in pairs:
            for arm in ('own', 'native'):
                trial = r[arm]
                grade = labels['train', ds, r['db'], trial['generated_sql'], r['gold']]
                trial['generated_ts'] = grade['ts']
                if trial['generated_sql'] == trial['candidate_sql']:
                    assert grade['ts'] == trial['candidate_ts']
        report[ds] = dict(all_slots=summarize(pairs), P3=summarize([r for r in pairs if r['slot'] == 3]))
        report[ds]['P3_changed_cases'] = [
            r for r in pairs if r['slot'] == 3 and r['own']['generated_ts'] != r['native']['generated_ts']
        ]
    (HERE / 'generation_scores.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')


if __name__ == '__main__':
    main()
