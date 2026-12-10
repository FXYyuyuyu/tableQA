"""Reconstruct e498 submissions and score all six metrics on dev."""
import itertools
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

from evaluate import stats
from build import sources
from replay import choose

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent
METRICS = ('em', 'ex', 'ts')


def read(path):
    return json.loads(path.read_text())


def reconstruct(ds):
    train = read(HERE / f'features_train_{ds}.json')
    dev = read(HERE / f'features_dev_{ds}.json')
    dbs = {r['db'] for r in dev}
    matrix = stats([r for r in train if r['db'] not in dbs])[0]
    _, base, pool, meta = sources(ds, 'dev')
    seeds = read(next(EXPERIMENTS.glob(f'e496*/edit_dev_{ds}.json')))['events']
    seed_by_turn = {r['i']: r['picks'].get('current_unstratified') for r in seeds}
    assert len(dev) == len(base) == len(pool) == len(meta)
    lora_dir = next(EXPERIMENTS.glob('e500_*'))
    lora_rows = read(lora_dir / f'dev_{ds}.json')
    lora_picks = read(lora_dir / 'aug_dev_picks.json')
    offset = sum(len(read(lora_dir / f'train_{d}.json')) for d in ('sparc', 'cosql'))
    if ds == 'cosql':
        offset += len(read(lora_dir / 'dev_sparc.json'))
    assert len(lora_rows) == len(dev)
    rows = []
    for i, (r, b, p, m) in enumerate(zip(dev, base, pool, meta)):
        identity = (b['db'], str(b['did']), b['tid'])
        assert all((x['db'], str(x['did']), x['tid']) == identity for x in (r, m))
        assert (str(p['did']), p['tid']) == identity[1:]
        if not r['tid']:
            previous, questions = None, []
        seed = seed_by_turn.get(i)
        sqls = p['sqls']
        candidates = r['g']
        penalty = None
        incumbent = r['bi']
        if r['tid'] and incumbent >= 0:
            votes = [len(c['slots']) for c in candidates]
            scores = [
                count - sum(matrix[a, z] for a, z in itertools.combinations(c['slots'], 2))
                for c, count in zip(candidates, votes)
            ]
            winner = max(range(len(scores)), key=scores.__getitem__)
            if votes[incumbent] == max(votes) and scores[winner] > scores[incumbent] + 1e-8:
                penalty = candidates[winner]['slots'][0]
        start = b['sql'] if seed is None else sqls[seed]
        carry = None
        if r['tid']:
            carry = choose(ds, r['db'], m['q'], start, sqls, previous, True, ' '.join(questions))
        active = seed if carry is None else carry
        frozen = r['anchor'] if r['anchor'] is not None else penalty
        rolling = active if active is not None else penalty
        picks = {'grounded': r['anchor'], 'tie_penalty': penalty, 'combined': frozen, 'rolling': rolling}
        sql_by_arm = {a: b['sql'] if s is None else sqls[s] for a, s in picks.items()}
        previous = sql_by_arm['rolling']
        questions.append(m['q'])
        lora = lora_rows[i]
        assert (lora['db'], str(lora['did']), lora['tid']) == identity
        k = lora_picks.get(str(offset + i), 0)
        lora_sql = lora['choices'][k]['sql'] if k else b['sql']
        lora_ts = lora['choices'][k]['y'] if k else r['base']
        sql_by_arm.update(lora=lora_sql, combined_lora=lora_sql if k else sql_by_arm['combined'])
        cached_ts = {a: r['base'] if s is None else r['flags'][s] for a, s in picks.items()}
        cached_ts.update(lora=lora_ts, combined_lora=lora_ts if k else cached_ts['combined'])
        rows.append(dict(did=r['did'], tid=r['tid'], db=r['db'], gold=m['gold'], base_sql=b['sql'],
                         base=b['after'], sql=sql_by_arm,
                         cached_ts=cached_ts))
    return rows


def aggregate(rows, arm):
    by_dialog = defaultdict(list)
    for r in rows:
        by_dialog[r['did']].append(r[arm])
    return {
        scope + '_' + metric: sum(values) * 100 / len(values)
        for metric in METRICS
        for scope, values in (
            ('qm', [r[arm][metric] for r in rows]),
            ('im', [all(x[metric] for x in d) for d in by_dialog.values()]),
        )
    }


def main(ds):
    rows = reconstruct(ds)
    jobs = {
        ('dev', ds, r['db'], sql, r['gold'])
        for r in rows if any(s != r['base_sql'] for s in r['sql'].values())
        for sql in set(r['sql'].values()) | {r['base_sql']}
    }
    jobfile = HERE / f'six_metrics_jobs_{ds}.json'
    jobfile.write_text(json.dumps(sorted(jobs)))
    subprocess.run([sys.executable, str(HERE / 'grade_six.py'), str(jobfile)], check=True)
    evaluated = {tuple(key): metrics for key, metrics in read(jobfile.with_suffix('.labels'))}
    audit = []
    for r in rows:
        for arm, sql in r['sql'].items():
            if sql == r['base_sql']:
                r[arm] = r['base']
            else:
                r[arm] = evaluated['dev', ds, r['db'], sql, r['gold']]
            if bool(r[arm]['ts']) != bool(r['cached_ts'][arm]):
                audit.append((r['did'], r['tid'], arm, 'ts'))
        key = ('dev', ds, r['db'], r['base_sql'], r['gold'])
        if key in evaluated:
            audit.extend((r['did'], r['tid'], 'base', m) for m in METRICS
                         if bool(evaluated[key][m]) != bool(r['base'][m]))
    result = {arm: aggregate(rows, arm) for arm in ('base', *rows[0]['sql'])}
    archive = read(HERE / f'result_{ds}.json')['dev']
    rolling = read(HERE / f'rolling_dev_{ds}.json')['vs_original']
    lora = read(next(EXPERIMENTS.glob('e500*/result_augdiff.json')))['scores']['contrast_cal']['dev'][ds]
    for arm in rows[0]['sql']:
        if arm == 'combined_lora':
            continue
        expected = [lora['qm'], lora['im']] if arm == 'lora' else rolling if arm == 'rolling' else archive[arm]
        assert abs(result[arm]['qm_ts'] - result['base']['qm_ts']
                   - (expected[0][0] - expected[0][1]) * 100 / len(rows)) < 1e-8, (arm, audit)
        dialogs = len({r['did'] for r in rows})
        assert abs(result[arm]['im_ts'] - result['base']['im_ts']
                   - (expected[1][0] - expected[1][1]) * 100 / dialogs) < 1e-8, (arm, audit)
    output = dict(scores=result, audit=audit, scored_sql_pairs=len(jobs),
                  changed={a: sum(r['sql'][a] != r['base_sql'] for r in rows) for a in rows[0]['sql']})
    (HERE / f'six_metrics_dev_{ds}.json').write_text(json.dumps(output, indent=2) + '\n')


if __name__ == '__main__':
    main(sys.argv[1])
