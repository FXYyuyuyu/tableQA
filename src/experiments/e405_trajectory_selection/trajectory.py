"""Database-held-out test of prefix evidence for reranking independent chain trajectories."""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent/'e404_blind_followup'))
from trial import DATASETS, dialogues, fold, load, structure
sys.path.insert(0, str(OUT.parent/'e404_blind_followup'))
from evaluate import compare, truth


def features(row, counts, slot):
    sig = row['sig'][slot]
    profile = structure(row['sql'][slot])
    return [counts[sig]/7 if sig is not None else 0, int(profile is not None),
            *[int(bit) for bit in profile or '000000']]


def prepare():
    cache, em = load()
    dialogs, pairs = [], []
    for ds in DATASETS:
        for rows in dialogues(ds, cache, em):
            history = []
            dialogs.append(rows)
            for r in rows:
                k = r['k']
                sig = r['sig']
                counts = Counter(s for s in sig if s is not None)
                r['pair_ids'] = []
                if history and sig[k] is not None:
                    past = np.asarray(history)
                    prefix = np.concatenate([past.mean(axis=0), past[-1]], axis=1)
                    seen = {sig[k], None}
                    for a, s in enumerate(sig):
                        if s in seen:
                            continue
                        seen.add(s)
                        base = features(r, counts, k)
                        alternative = features(r, counts, a)
                        now = [*base, *alternative, len(counts)/7, sum(counts.values())/7]
                        temporal = [*prefix[k], *prefix[a]]
                        r['pair_ids'].append(len(pairs))
                        pairs.append(dict(ds=ds, key=(ds,r['did'],r['j']), fold=fold(r['db']), alt=a,
                                          now=now, augmented=now+temporal,
                                          delta=int(r['lab'][a]['ts'])-int(r['lab'][k]['ts'])))
                history.append([[counts[s]/7 if s is not None else 0, int(s is not None and s == sig[k]),
                                 int(s is not None), int(bool(r['sql'][i]) and r['sql'][i] == r['sql'][k])]
                                for i, s in enumerate(sig)])
    return dialogs, pairs


def main():
    dialogs, pairs = prepare()
    scores = {a: np.full(len(pairs), np.nan) for a in ('now','augmented')}
    folds, events = [], []
    for f in range(5):
        train = [p for p in pairs if p['fold'] != f and p['delta']]
        test_ids = [i for i,p in enumerate(pairs) if p['fold'] == f]
        sizes = Counter(p['key'] for p in train)
        weights = [1/sizes[p['key']] for p in train]
        y = [p['delta'] > 0 for p in train]
        folds.append(dict(fold=f, training_turns=len(sizes), training_pairs=len(y), test_pairs=len(test_ids)))
        for arm in scores:
            model = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=1000))
            model.fit([p[arm] for p in train], y, logisticregression__sample_weight=weights)
            scores[arm][test_ids] = model.predict_proba([pairs[i][arm] for i in test_ids])[:,1]
    assert all(np.isfinite(s).all() for s in scores.values())
    report = {}
    for ds in DATASETS:
        obs, actions, static = defaultdict(list), defaultdict(Counter), np.zeros(7,dtype=int)
        dbs = []
        for rows in dialogs:
            if rows[0]['ds'] != ds:
                continue
            dbs.append(rows[0]['db'])
            flags = defaultdict(list)
            static += np.all([[l['ts'] for l in r['lab']] for r in rows],axis=0)
            for r in rows:
                ids = r['pair_ids']
                for arm in ('base', *scores):
                    k = r['k']
                    if arm != 'base' and ids:
                        actions[arm]['contested_turns'] += 1
                        idx = max(ids, key=lambda i: scores[arm][i])
                        if scores[arm][idx] >= 2/3:
                            k = pairs[idx]['alt']
                            change = pairs[idx]['delta']
                            actions[arm]['switches'] += 1
                            actions[arm]['wins'] += change > 0
                            actions[arm]['losses'] += change < 0
                            events.append(dict(ds=ds, did=r['did'], db=r['db'], tid=r['j'], arm=arm,
                                               before=r['k'], after=k, probability=scores[arm][idx], delta=change))
                    flags[arm].append(r['lab'][k])
            for arm, labs in flags.items():
                obs[arm].append(truth(labs))
                after, before = (all(x['ts'] for x in flags[a]) for a in (arm,'base'))
                actions[arm]['dialog_wins'] += after and not before
                actions[arm]['dialog_losses'] += before and not after
        results = {arm:compare(np.array(v), np.array(obs['base']), np.array(dbs)) for arm,v in obs.items()}
        results['augmented_minus_now'] = compare(np.array(obs['augmented']), np.array(obs['now']), np.array(dbs))
        report[ds] = dict(metrics=results, actions=actions, static_slot_dialogues=static.tolist())
        print(ds, dict(actions), np.round(results['augmented']['delta'],2), flush=True)
    (OUT/'report.json').write_text(json.dumps(dict(datasets=report, folds=folds), indent=2))
    (OUT/'switches.json').write_text(json.dumps(events, indent=2))


if __name__ == '__main__':
    main()
