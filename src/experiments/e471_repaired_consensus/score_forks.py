"""Paired first-exposure outcomes, with no extrapolation to later turns."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from score_trial import H, read, write, score_job


def wins_losses(pairs):
    return [sum(a>b for a,b in pairs), sum(a<b for a,b in pairs)]


def main():
    report = {}
    for ds in ('sparc','cosql'):
        rows = read(H/f'fork_pool_{ds}.json')
        cases = {r['did']:r for r in read(H/f'exposure_{ds}.json')['cases']}
        source = {(r['did'],r['tid']):r for r in read(H.parent/'e383_baseline_interface'/f'pool_{ds}_scoped_values.json')}
        jobs = {('train',ds,r['db'],sql,r['gold']) for r in rows for v in r['arms'].values()
                for sql in [v['chosen'], *v['slots']]}
        for case in cases.values():
            donor = source[case['did'],case['j']]
            jobs.update(('train',ds,donor['db'],sql,donor['gold']) for sql in case['before'] + case['after'])
        with ProcessPoolExecutor(6) as pool:
            labels = dict(pool.map(score_job,sorted(jobs),chunksize=2))
        comparisons = defaultdict(lambda: defaultdict(list))
        changes = []
        for row in rows:
            def grade(sql):
                return labels['train',ds,row['db'],sql,row['gold']]
            row['labels'] = {a:grade(p['chosen']) for a,p in row['arms'].items()}
            row['slot_labels'] = {a:[grade(s)['ts'] for s in p['slots']] for a,p in row['arms'].items()}
            case = cases[row['did']]
            donor = source[case['did'],case['j']]
            row['history_ts'] = {a:[labels['train',ds,donor['db'],sql,donor['gold']]['ts'] for sql in case[a]] for a in ('before','after')}
            comparisons['after-before']['history_input_slots'].extend(zip(row['history_ts']['after'],row['history_ts']['before']))
            for a,b in [('after','before'),('before','archive_gate')]:
                pairs = comparisons[f'{a}-{b}']
                la,lb = row['labels'][a],row['labels'][b]
                sa,sb = row['slot_labels'][a],row['slot_labels'][b]
                for metric in ('ts','ex','em'):
                    pairs[metric].append((la[metric],lb[metric]))
                pairs['coverage'].append((any(sa),any(sb)))
                pairs['affected_slots'].extend((sa[k],sb[k]) for k in row['affected'])
            if row['labels']['after']['ts'] != row['labels']['before']['ts']:
                changes.append({k:row[k] for k in ('did','tid','db','q','labels')})
        report[ds] = dict(turns=len(rows), databases=len({r['db'] for r in rows}),
                          slots=sum(len(r['affected']) for r in rows), cases=changes,
                          paired={key:{m:wins_losses(p) for m,p in metrics.items()} for key,metrics in comparisons.items()})
        write(H/f'fork_paired_{ds}.json',rows)
    write(H/'fork_report.json',report)


if __name__ == '__main__':
    main()
