"""Fixed-deployment, one-turn oracle diagnostic. No dev-based selection rule."""
import importlib.util
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
import pickle

OUT = Path(__file__).resolve().parent
EXPS = OUT.parent
os.environ['EXPERIMENT_OUT'] = str(OUT)
spec = importlib.util.spec_from_file_location('formal_core', EXPS / 'e345_dev_fullstack/run.py')
core = importlib.util.module_from_spec(spec)
spec.loader.exec_module(core)
import sel

METRICS = ('em', 'ex', 'ts')
ROSE = {'sparc': (65.75, 78.72, 72.73, 50.00, 62.56, 55.21),
        'cosql': (63.16, 74.48, 68.62, 36.18, 50.85, 41.30)}


def analyze(dataset, cache):
    meta = json.loads((EXPS / 'e273_select_train' / f'cache_dev_e335ng_{dataset[0]}.json').read_text())
    frozen = json.loads((EXPS / 'e429_final_system' / f'paired_{dataset}.json').read_text())
    candidates = core.formal_candidates(dataset, meta, sel)
    assert len(candidates) == len(frozen)
    dialogs = defaultdict(list)
    for row, submission in zip(candidates, frozen):
        assert all(row[k] == submission[k] for k in ('did', 'tid', 'db'))
        arm = submission['arms']['full']
        gold = ' '.join(row['gold'].strip('\t ;').split())
        labels = []
        for candidate in row['cands']:
            packet = cache['label', (dataset, candidate['sql'] or 'SELECT *', gold, row['db'])]
            assert not packet['error']
            labels.append(packet['value'])
        assert [label['ts'] for label in labels] == arm['slots']
        dialogs[row['did']].append((arm['final'], labels))
    thresholds = {}
    for i, metric in enumerate(METRICS * 2):
        units = ([turn[0][metric] for dialogue in dialogs.values() for turn in dialogue] if i < 3
                 else [all(turn[0][metric] for turn in dialogue) for dialogue in dialogs.values()])
        matches = [n for n in range(len(units) + 1) if round(100*n/len(units), 2) == ROSE[dataset][i]]
        assert len(matches) == 1
        thresholds[('QM-' if i < 3 else 'IM-') + metric] = dict(
            total=len(units), correct=sum(units), rose_inferred=matches[0],
            strict_net_needed=max(0, matches[0] + 1 - sum(units)))
    by_metric = {}
    for metric in METRICS:
        counts = Counter()
        for dialogue in dialogs.values():
            missed = [(i, turn) for i, turn in enumerate(dialogue) if not turn[0][metric]]
            if len(missed) != 1:
                continue
            i, (original, labels) = missed[0]
            stage = 'first' if i == 0 else 'followup'
            counts['one_miss'] += 1
            passing = [label for label in labels if label[metric]]
            if not passing:
                counts['missing_' + stage] += 1
            else:
                counts['present_' + stage] += 1
                counts['present_preserves_all_correct_turn_metrics'] += any(
                    all(not original[k] or label[k] for k in METRICS) for label in passing)
        by_metric[metric] = counts
    return dict(thresholds=thresholds, one_miss=by_metric)


if __name__ == '__main__':
    cache = pickle.loads((EXPS / 'e393_repair_contribution/work_cache.pkl').read_bytes())
    report = {ds: analyze(ds, cache) for ds in ROSE}
    (OUT / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
