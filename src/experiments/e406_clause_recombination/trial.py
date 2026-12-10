"""Generate bound SELECT/body combinations from the frozen candidate pool and test novel SQL."""
import importlib.util
import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import sqlglot
from sqlglot import exp

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
sys.path.insert(0, str(OUT.parent/'e404_blind_followup'))
from evaluate import compare, truth
from trial import DATASETS, dialogues, load

EVAL = OUT.parent/'e392_history_factorial/evaluate_full.py'


def evaluator():
    spec = importlib.util.spec_from_file_location('frozen_train_labels', EVAL)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m.E.B.init_worker()
    return m


def init():
    global M
    M = evaluator()


def label(job):
    ds, sql, gold, db = job
    # Raw SQLite execution is an inference-time validity gate. Reference evaluation follows it.
    valid = M.E.execute(sql, ROOT/'data'/ds/'database'/db/(db+'.sqlite'), typed=False)
    if valid is None:
        return job, None
    lab = M.E.target_label(ds, sql, gold, db)['normal']
    _, em = M.V.em_worker((sql,gold,db))
    if em['error']:
        raise RuntimeError(em['error'])
    return job, dict(lab, em=em['value'])


def render(node):
    return node.sql(dialect='sqlite', normalize=True)


@lru_cache(None)
def dissect(sql):
    try:
        node = sqlglot.parse_one(sql, read='sqlite')
    except sqlglot.errors.SqlglotError:
        return None
    if not isinstance(node, exp.Select) or node.args.get('with_') or not node.args.get('from_'):
        return None
    if any(s is not node for s in node.find_all(exp.Select)):
        return None
    projection = exp.Select(expressions=[x.copy() for x in node.expressions])
    if node.args.get('distinct'):
        projection.set('distinct',node.args['distinct'].copy())
    body = node.copy()
    body.set('expressions', [exp.Star()])
    body.set('distinct',None)
    binding = (render(node.args['from_']), tuple(render(j) for j in node.args.get('joins',[])))
    return binding, render(projection), render(body), render(node)


def winner(tallies, minimum):
    ranking = tallies.most_common(2)
    if ranking and ranking[0][1] >= minimum and (len(ranking) == 1 or ranking[0][1] > ranking[1][1]):
        return ranking[0][0]


def combine(proj, body):
    donor = sqlglot.parse_one(proj, read='sqlite')
    recipient = sqlglot.parse_one(body, read='sqlite')
    recipient.set('expressions', donor.expressions)
    recipient.set('distinct', donor.args.get('distinct'))
    return render(recipient)


def variants(sqls):
    groups = defaultdict(list)
    existing = set()
    for s in sqls:
        item = dissect(s)
        if item:
            binding, proj, body, original = item
            existing.add(original)
            groups[binding].append((proj,body))
    top = winner(Counter({key:len(v) for key,v in groups.items()}),4)
    novel = set()
    proposed = None
    for binding, entries in groups.items():
        ps = Counter(p for p,b in entries)
        bs = Counter(b for p,b in entries)
        if len(ps) < 2 or len(bs) < 2:
            continue
        # Existing component pairs necessarily reconstruct the existing original.
        observed = set(entries)
        best = (winner(ps,2),winner(bs,2))
        for p in ps:
            for b in bs:
                if (p,b) in observed:
                    continue
                sql = combine(p,b)
                if sql in existing:
                    continue
                novel.add(sql)
                if binding == top and (p,b) == best:
                    proposed = sql
    return novel, proposed


def main():
    cache, em = load()
    rows_by_ds, jobs = defaultdict(list), set()
    for ds in DATASETS:
        gold = {(t['did'],t['tid']):t['gold'] for t in json.loads(
            (OUT.parent/'e383_baseline_interface'/f'pool_{ds}_scoped_values.json').read_text())}
        for rows in dialogues(ds,cache,em):
            dialog = []
            for r in rows:
                covered = any(x['ts'] for x in r['lab'])
                novel, pick = variants(r['sql'])
                def key(s):
                    return (ds,s,gold[r['did'],r['j']],r['db'])
                possible = [key(s) for s in sorted(novel)] if not covered else []
                chosen = key(pick) if pick else None
                jobs.update(possible)
                if chosen:
                    jobs.add(chosen)
                dialog.append(dict(base=r['lab'][r['k']],covered=covered,possible=possible,pick=chosen,
                                   db=r['db'],did=r['did'],tid=r['j']))
            rows_by_ds[ds].append(dialog)
    print('unique evaluation jobs',len(jobs),flush=True)
    del cache, em
    with ProcessPoolExecutor(6,initializer=init) as workers:
        results = dict(workers.map(label,sorted(jobs),chunksize=1))
    report, events = {}, []
    for ds, dialogs in rows_by_ds.items():
        diag = Counter()
        base, actual, dbs = [], [], []
        for dialog in dialogs:
            fb, fa, cb, ca = [], [], [], []
            for r in dialog:
                b = r['base']
                proposed = results[r['pick']] if r['pick'] else None
                a = b if proposed is None else proposed
                if r['pick']:
                    diag['proposed'] += 1
                if proposed is not None:
                    diag['switched'] += 1
                    diag['wins'] += bool(a['ts'] and not b['ts'])
                    diag['losses'] += bool(b['ts'] and not a['ts'])
                possible = [k for k in r['possible'] if results[k] is not None and results[k]['ts']]
                before = r['covered']
                diag['uncovered'] += not before
                diag['uncovered_with_combination'] += bool(r['possible'])
                diag['uncovered_with_executable_combination'] += any(results[k] is not None for k in r['possible'])
                diag['new_coverage'] += bool(possible)
                if possible or proposed is not None:
                    events.append(dict(ds=ds,did=r['did'],tid=r['tid'],db=r['db'],verified=[k[1] for k in possible],
                                       submitted=r['pick'][1] if proposed is not None else None, baseline=b, policy=a))
                fb.append(b); fa.append(a); cb.append(before); ca.append(before or bool(possible))
            base.append(truth(fb)); actual.append(truth(fa)); dbs.append(r['db'])
            diag['dialog_wins'] += actual[-1][5] > base[-1][5]
            diag['dialog_losses'] += actual[-1][5] < base[-1][5]
            diag['new_dialogue_coverage'] += all(ca) and not all(cb)
        report[ds] = dict(diagnostic={k:int(v) for k,v in diag.items()},
                          actual=compare(np.array(actual),np.array(base),np.array(dbs)))
        print(ds,report[ds]['diagnostic'],flush=True)
    (OUT/'report.json').write_text(json.dumps(report,indent=2))
    (OUT/'events.json').write_text(json.dumps(events,indent=2))


if __name__ == '__main__':
    main()
