"""Replay five cumulative ablations from archived Qwen3-8B predictions."""
import importlib.util
import json
import os
import pickle
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

OUT = Path(__file__).resolve().parent
EXPS = OUT.parent
ROOT = EXPS.parents[1]
os.chdir(ROOT)
sys.path[:0] = [str(EXPS / name) for name in (
    'e158_calibration_hints', 'e422_observed_exclusion', 'e418_exclusion')]
from h1_rule import rewrite as rewrite_projection
from guard import submit as apply_exclusion

# Match the common submission formatter used in e402 and e429.
flags = 'W4 W5 W5B W6 W7 W9 W11 W12 W15 W13 UGROUND IXPREF NOJ2 NOR4PREF UNCAST R2_PREC'.split()
os.environ.update({flag: '1' for flag in flags})
rewrite_path = EXPS / 'e316_paper_runs/em_rewrite_abl.py'
namespace = {}
exec(compile(rewrite_path.read_text().split('split = sys.argv[1]')[0], str(rewrite_path), 'exec'), namespace)
rewrite_sql = namespace['rewrite']
ARMS = ('p1_once', 'p1_seven', 'raw_text', 'fixed_text', 'fixed_full')
METRICS = ('em', 'ex', 'ts')


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    scratch = path.with_suffix('.tmp')
    scratch.write_text(json.dumps(data, ensure_ascii=False))
    scratch.replace(path)


@lru_cache(None)
def normalize(sql, question, db):
    sql = rewrite_projection(sql, question, True) or sql
    sql = rewrite_sql(sql, db) or sql
    return rewrite_projection(sql, question, True) or sql


@lru_cache(None)
def official_evaluator():
    path = EXPS / 'e418_exclusion/score.py'
    spec = importlib.util.spec_from_file_location('e475_dev_scoring', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.label


def text_vote(candidates):
    # Counter preserves insertion order; ties go to the earliest contributing slot.
    support = Counter(sql for sql in candidates if sql)
    return max(support, key=support.get) if support else 'SELECT *'


def pools(inputs, runs):
    table = [[] for _ in inputs]
    for run in runs:
        with (ROOT / 'src/runs' / run / 'traces.jsonl').open() as stream:
            trajectory = {}
            for line in stream:
                entry = json.loads(line)
                key = (str(entry['dialog_id']), entry['turn_id'], entry['db_id'], entry['question'])
                assert key not in trajectory
                trajectory[key] = entry['pred_sql'] or ''
        assert len(trajectory) == len(inputs)
        for row, pool in zip(inputs, table):
            pool.append(trajectory[row['did'], row['tid'], row['db'], row['q']])
    return table


def summarize(rows, arm):
    turns = [row['arms'][arm]['final'] for row in rows]
    dialogs = defaultdict(list)
    for row, labels in zip(rows, turns):
        dialogs[row['did']].append(labels)
    return ([100 * sum(v[k] for v in turns) / len(turns) for k in METRICS] +
            [100 * sum(all(v[k] for v in dialog) for dialog in dialogs.values()) / len(dialogs)
             for k in METRICS])


def replay(ds, audit, labels):
    inputs = read(EXPS / 'e273_select_train' / f'cache_dev_e335ng_{ds[0]}.json')
    reference = read(EXPS / 'e429_final_system' / f'paired_{ds}.json')
    picks = read(EXPS / 'e402_selector_ablation' / f'choices_{ds}.json')
    changes = {(c['did'], c['tid'], c['slot']): c for c in
               read(EXPS / 'e393_repair_contribution' / f'candidate_changes_{ds}.json')}
    names = [run['run'] for run in audit['runs']]
    seeds = audit['sampling_sidecars'][:7]
    assert [(s['seed'], s['temperature'], s['top_p'], s['top_k'], s['sync']) for s in seeds] == [
        (1000 + i, 0.6, 0.95, 20, False) for i in range(7)]
    hetero = pools(inputs, names[:7])
    samples = pools(inputs, names[7:14])
    assert len(inputs) == len(reference) == len(picks)
    states = {}
    rows = []
    for row, raw, sampled, ref, pick in zip(inputs, hetero, samples, reference, picks):
        did, tid, db, question = (row[k] for k in ('did', 'tid', 'db', 'q'))
        assert all((did, tid, db) == (other['did'], other['tid'], other['db']) for other in (ref, pick))
        if tid == 0:
            states.clear()
        repaired = list(raw)
        for slot, sql in enumerate(raw):
            correction = changes.get((did, tid, slot))
            if correction:
                assert correction['before'] == sql
                repaired[slot] = correction['after']
        submitted = {}
        known = {arm['sql']: arm['final'] for arm in ref['arms'].values()}
        gold = ' '.join(row['gold'].strip('\t ;').split())
        for name, candidates in zip(ARMS, (sampled[:1], sampled, raw, repaired)):
            sql = normalize(text_vote(candidates), question, db)
            if question.strip() == '* I have left the chat *':
                sql = 'SELECT *'  # Same deployed terminal response in every arm.
            if name == 'fixed_text':
                assert sql == pick['variants']['text']['submitted']
            database = ROOT / 'data' / ds / 'database' / db / (db + '.sqlite')
            sql, states[name], _ = apply_exclusion(question, sql, database, states.get(name))
            if name == 'fixed_text':
                assert sql == ref['arms']['text']['sql']
            key = (ds, sql, gold, db)
            if sql in known:
                label = known[sql]
            elif key in labels:
                label = labels[key]
            else:
                label = labels[key] = official_evaluator()('dev', ds, db, sql, row['gold'])
            submitted[name] = {'sql': sql, 'final': label}
        submitted['fixed_full'] = {k: ref['arms']['full'][k] for k in ('sql', 'final')}
        rows.append(dict(did=did, tid=tid, db=db, arms=submitted))
    expected = (1203, 422) if ds == 'sparc' else (1007, 293)
    assert (len(rows), len({r['did'] for r in rows})) == expected
    write(OUT / f'paired_{ds}.json', rows)
    return {arm: summarize(rows, arm) for arm in ARMS}


if __name__ == '__main__':
    audit = read(EXPS / 'e394_budget_audit/audit_report.json')['datasets']
    labels = {}
    for folder in ('e393_repair_contribution', 'e396_dev_history/sampling'):
        cache = pickle.loads((EXPS / folder / 'work_cache.pkl').read_bytes())
        labels.update({k[1]: v['value'] for k, v in cache.items() if k[0] == 'label' and not v['error']})
        del cache
    results = {}
    for ds in ('sparc', 'cosql'):
        results[ds] = replay(ds, audit[ds], labels)
        print(ds, results[ds], flush=True)
    write(OUT / 'report.json', results)
