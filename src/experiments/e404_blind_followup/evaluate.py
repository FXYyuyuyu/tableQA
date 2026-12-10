import json
from collections import Counter, defaultdict

import numpy as np

from trial import DATASETS, OUT, dialogues, load, structure

ARMS = ('base', 'context', 'question', 'reference_structure')
KEYS = ('em', 'ex', 'ts')


def truth(rows):
    turns = np.asarray([[r[k] for k in KEYS] for r in rows], dtype=int)
    return np.r_[turns.sum(axis=0), turns.all(axis=0), len(rows), 1]


def compare(values, base, dbs):
    total = values.sum(axis=0)
    denom = np.repeat(total[6:8], 3)
    change = values - base
    units = np.array(sorted(set(dbs)))
    db_change = np.array([change[dbs == db].sum(axis=0)[:6] for db in units])
    db_sizes = np.array([base[dbs == db].sum(axis=0)[6:] for db in units])
    draws = np.random.default_rng(404).multinomial(len(units), [1/len(units)]*len(units), size=10000)
    boot = 100*(draws @ db_change)/np.repeat(draws @ db_sizes, 3, axis=1)
    return dict(score=(100*total[:6]/denom).tolist(), delta=(100*change.sum(axis=0)[:6]/denom).tolist(),
                ci=np.percentile(boot, [2.5, 97.5], axis=0).T.tolist())


def main():
    cache, em = load()
    panel = {(r['ds'], r['did'], r['tid']): r for r in json.loads((OUT/'panel.json').read_text())}
    data = {}
    for ds in DATASETS:
        source = OUT.parent/'e392_history_factorial'
        gold = {(r['did'], r['tid']): r['gold'] for r in json.loads(
            (OUT.parent/'e383_baseline_interface'/f'pool_{ds}_scoped_values.json').read_text())}
        diag, counts = Counter(), defaultdict(Counter)
        dbs, table = [], defaultdict(list)
        archives = open(source/f'dialogs_{ds}.jsonl')
        for rows, line in zip(dialogues(ds, cache, em), archives):
            archive = json.loads(line)
            assert rows[0]['did'] == archive['did'] and len(rows) == len(archive['turns'])
            flags = defaultdict(list)
            cover, union, fixed_slots = [], [], set(range(7))
            for row, t in zip(rows, archive['turns']):
                key = (ds, row['did'], row['j'])
                k = row['k']
                base = row['lab'][k]
                original = gold[key[1:]]
                covered = {i for i, lab in enumerate(row['lab']) if lab['ts']}
                fixed_slots &= covered
                cover.append(bool(covered))
                def correct(chain):
                    v = cache[ds, chain['pred_sql'], original, row['db']]['value']
                    return v['labels'][v['sql']]['normal']['ts']
                union.append(bool(covered) or any(correct(c) for arm in t['arms'].values() for c in arm['chains']))
                assert row['j'] or cover[-1] == union[-1]
                for arm in ARMS:
                    picked = k
                    if key in panel and arm != 'base':
                        p = panel[key]
                        ref = structure(original)
                        bits = ref
                        if arm != 'reference_structure':
                            a = json.loads((OUT/'answers'/f'{ds}-{key[1]}-{key[2]}-{arm}.json').read_text())
                            bits = a['bits']
                            for unit, val in a['usage'].items():
                                if isinstance(val, int):
                                    counts[arm][unit] += val
                        c = counts[arm]
                        c['eligible'] += 1
                        c['valid'] += bits is not None
                        c['reference_parseable'] += ref is not None
                        c['correct_structure'] += ref is not None and bits == ref
                        alt = row['lab'][p['alt']]
                        c['can_win'] += bool(alt['ts'] and not base['ts'])
                        c['can_lose'] += bool(base['ts'] and not alt['ts'])
                        if bits == p['profile'][1]:
                            picked = p['alt']
                            c['switch'] += 1
                            c['wins'] += bool(alt['ts'] and not base['ts'])
                            c['losses'] += bool(base['ts'] and not alt['ts'])
                    flags[arm].append(row['lab'][picked])
            for arm in ARMS:
                table[arm].append(truth(flags[arm]))
                a, b = (all(s['ts'] for s in flags[x]) for x in (arm, 'base'))
                counts[arm]['dialog_wins'] += bool(a and not b)
                counts[arm]['dialog_losses'] += bool(b and not a)
            dbs.append(rows[0]['db'])
            diag.update(dict(turns=len(rows), dialogues=1, independent_covered=sum(cover), union_covered=sum(union),
                             baseline_correct=int(all(x['ts'] for x in flags['base'])),
                             fixed_chain_correct=int(bool(fixed_slots)), independent_oracle=int(all(cover)),
                             union_oracle=int(all(union)), first_uncovered=int(not cover[0]),
                             uncovered_later_only=int(cover[0] and not all(cover))))
        archives.close()
        b = np.array(table['base'])
        assert b[:,6:].sum(axis=0).tolist() == ([1233,420] if ds == 'sparc' else [2058,600])
        report = {arm: compare(np.array(table[arm]), b, np.array(dbs)) for arm in ARMS}
        report['context_minus_question'] = compare(np.array(table['context']), np.array(table['question']), np.array(dbs))
        diag['databases'] = len(set(dbs))
        data[ds] = dict(metrics=report, paired=counts, diagnostic=diag)
    (OUT/'report.json').write_text(json.dumps(data, indent=2))
    for ds,d in data.items():
        print(ds, d['diagnostic'])
        for a in ARMS:
            print(a, np.round(d['metrics'][a]['score'], 2), d['paired'][a])


if __name__ == '__main__':
    main()
