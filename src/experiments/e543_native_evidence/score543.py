"""Evaluate frozen selection, candidate coverage, and paired evidence adoption."""
from collections import Counter, defaultdict
from itertools import combinations
from math import comb, log
from multiprocessing import get_context
import pickle
import sys

import numpy as np
import sqlparse

from run543 import ARMS, HERE, EXPS, read, write
from evidence543 import bound, has_binding

DS = sys.argv[1]
sys.argv = sys.argv[:2]
sys.path.insert(0, str(EXPS / 'e526_specialized_trio'))
import score526 as score

CONTRASTS = (
    ('native', 'archive'), ('current_text', 'native'), ('current_peer', 'native'),
    ('current_peer', 'current_text'), ('history_own', 'native'),
    ('history_peer', 'native'), ('history_peer', 'history_own'),
)


def clean(sql):
    return sql if len(sqlparse.split(sql)) == 1 else ''


def prepare(ds, jobs, cache):
    score.frozen_system()
    score.prepare(ds, jobs, cache)


def marks(left, right):
    return int(left and not right), int(right and not left)


def count_pairs(grouped, a, b):
    counts = Counter()
    differences = []
    flips = []
    for did, dialogue in grouped.items():
        x = [r['arms'][a] for r in dialogue]
        y = [r['arms'][b] for r in dialogue]
        ax = [v['label']['ts'] for v in x]
        bx = [v['label']['ts'] for v in y]
        aw, al = marks(all(ax), all(bx))
        counts.update(IM_win=aw, IM_loss=al)
        changed = []
        for row, first, second in zip(dialogue, x, y):
            w, l = marks(first['label']['ts'], second['label']['ts'])
            gain, loss = marks(any(first['ok']), any(second['ok']))
            gain6, loss6 = marks(first['ok'][1], second['ok'][1])
            counts.update(QM_win=w, QM_loss=l, cover_win=gain, cover_loss=loss,
                          P6_win=gain6, P6_loss=loss6,
                          new_cover_submitted=int(gain and first['label']['ts']))
            if w or l or gain or loss or gain6 or loss6:
                changed.append(dict(turn=row['tid'], QM=w-l, coverage=gain-loss, P6=gain6-loss6))
        if changed:
            flips.append(dict(did=did, db=dialogue[0]['db'], IM=aw-al, changes=changed))
        differences.append([sum(ax)-sum(bx), aw-al, len(dialogue)])
    diffs = np.asarray(differences)
    indices = np.random.default_rng(543).integers(len(diffs), size=(10000, len(diffs)))
    totals = diffs[indices].sum(axis=1)
    im_ci = np.percentile(100 * totals[:, 1] / len(diffs), (2.5, 97.5)).tolist()
    qm_ci = np.percentile(100 * totals[:, 0] / totals[:, 2], (2.5, 97.5)).tolist()
    n = counts['IM_win'] + counts['IM_loss']
    m = min(counts['IM_win'], counts['IM_loss'])
    sign_p = min(1, 2 * sum(comb(n, i) for i in range(m+1)) / (2**n))
    return dict(counts=counts, im_ci=im_ci, qm_ci=qm_ci, im_sign_p=sign_p, flips=flips)


def run(ds):
    ids = read(HERE / f'plan_{ds}.json')['ids']
    traces = {d: read(HERE / 'rollouts' / ds / f'{d}.json') for d in ids}
    meta = read(EXPS / 'e383_baseline_interface' / f'pool_{ds}_scoped_values.json')
    legacy = read(EXPS / 'e523_compact_roster' / f'rows_full_{ds}.json')
    inputs, jobs = [], set()
    for index, r in enumerate(meta):
        if r['did'] not in traces:
            continue
        trace = traces[r['did']][r['tid']]
        assert (trace['db'], trace['question']) == (r['db'], r['q'])
        pools = {a: list(map(clean, (trace['donors'][0]['sql'], trace['P6'][a]['sql'],
                                    trace['donors'][1]['sql']))) for a in ARMS}
        inputs.append((index, r, pools))
        jobs.update((ds, s, r['gold'], r['db']) for slots in pools.values() for s in slots)
    assert len(inputs) == sum(map(len, traces.values()))
    cache = pickle.loads((score.ARCHIVE / 'candidate_cache.pkl').read_bytes())
    score.HERE = HERE
    folder = HERE / 'score_cache'
    folder.mkdir(exist_ok=True)
    cache_file = folder / f'prepare_{ds}.pkl'
    if cache_file.exists():
        cache.update(pickle.loads(cache_file.read_bytes()))
    empty = next(v for (_, s, _, _), v in cache.items() if not s and not v['error'])
    cache.update({k: empty for k in jobs if not k[1]})
    if jobs - cache.keys():
        process = get_context('fork').Process(target=prepare, args=(ds, jobs, cache))
        process.start()
        process.join()
        if process.exitcode != 0:
            raise RuntimeError(f'candidate preparation exited {process.exitcode}')
        cache.update(pickle.loads(cache_file.read_bytes()))
    system = score.frozen_system()
    rows = score.select_rows(ds, inputs, jobs, ARMS, cache, {ds: {'S': system}})
    label_key = lambda r, s: ('train', ds, r['db'], s, r['gold'])
    grades = {}
    jobs = set()
    for row, (index, _, _) in zip(rows, inputs):
        old = legacy[index]
        assert (old['did'], old['tid'], old['q']) == (row['did'], row['tid'], row['q'])
        for source in old['arms'].values():
            if 'chosen' in source:
                grades[label_key(row, source['chosen'])] = source['label']
        for arm in row['arms'].values():
            jobs.update(label_key(row, sql) for sql in [arm['chosen'], *arm['slots']] if sql)
        row['arms']['archive'] = old['arms']['P167']
        row['arms']['seven'] = old['arms']['seven']
    grades.update(score.label(ds, jobs - grades.keys()))
    grouped = defaultdict(list)
    flags = {name: Counter() for name in ('current', 'history')}
    costs = defaultdict(Counter)
    operation = defaultdict(Counter)
    diversity = defaultdict(Counter)
    sources = defaultdict(Counter)
    for row in rows:
        did, turn, db = row['did'], row['tid'], row['db']
        trace = traces[did][turn]
        row['cards'] = trace['candidates']
        for a in ARMS:
            v = row['arms'][a]
            grade = lambda s: grades[label_key(row, s)] if s else score.ZERO
            v.update(label=grade(v['chosen']), ok=[grade(s)['ts'] for s in v['slots']])
            executions = [system.exq(sql, db) if sql else None for sql in v['slots']]
            signatures = [x['sig'] if x is not None else None for x in executions]
            clusters = Counter(x for x in signatures if x is not None)
            count = sum(clusters.values())
            if count:
                diversity[a].update(
                    entropy=-sum(n/count * log(n/count) for n in clusters.values()),
                    valid_rounds=1)
            diversity[a]['same_wrong_pairs'] += sum(
                not v['ok'][i] and not v['ok'][j] and signatures[i] is not None and signatures[i] == signatures[j]
                for i,j in combinations(range(len(signatures)), 2))
            for request in [*trace['donors'], trace['P6'][a]]:
                costs[a].update(calls=1, prompt=request['usage']['prompt_tokens'],
                                completion=request['usage']['completion_tokens'])
        for name, control in (('current', 'current_text'), ('history', 'history_own')):
            card = row['cards'][name]
            if card is None:
                continue
            sources[name][card['source']] += 1
            peer = name + '_peer'
            counts = flags[name]
            target = row['arms'][peer]
            base = row['arms'][control]
            found_peer = has_binding(ds, db, target['slots'][1], card)
            found_control = has_binding(ds, db, base['slots'][1], card)
            scope_known = all(bound(ds, db, r['slots'][1]) is not None for r in (target, base))
            w, l = marks(target['ok'][1], base['ok'][1])
            q, z = marks(target['label']['ts'], base['label']['ts'])
            r, s = marks(found_peer, found_control) if scope_known else (0, 0)
            attrs = dict(fired=1, scope_unknown=int(not scope_known),
                         component_win=r, component_loss=s, P6_win=w, P6_loss=l,
                         QM_win=q, QM_loss=z, supported_win=int(r and w), supported_loss=int(r and l))
            counts.update(**attrs)
            operation[f"{name}/{card['kind']}"].update(**attrs)
            row.setdefault('adoption', {})[name] = dict(peer=found_peer, control=found_control,
                                                       scope_known=scope_known)
        grouped[did].append(row)

    summaries = {}
    for a in (*ARMS, 'archive', 'seven'):
        q = sum(r['arms'][a]['label']['ts'] for r in rows)
        im = sum(all(r['arms'][a]['label']['ts'] for r in dialog) for dialog in grouped.values())
        cover = sum(any(r['arms'][a]['ok']) for r in rows)
        summaries[a] = dict(QM=q, IM=im, coverage=cover)
        if a != 'seven':
            slot_ok = [r['arms'][a]['ok'] for r in rows]
            summaries[a]['slot_correct'] = [sum(ok[k] for ok in slot_ok) for k in range(3)]
            summaries[a]['slot_only_correct'] = [sum(ok[k] and sum(ok) == 1 for ok in slot_ok)
                                                for k in range(3)]
    addressability = {}
    for name in flags:
        # Main source-only contrast rolls its own private prefix forward after the first message.
        touched = {d: min(r['tid'] for r in turns if r['cards'][name]) for d, turns in grouped.items()
                   if any(r['cards'][name] for r in turns)}
        direct = 0
        too_late = 0
        for d, turns in grouped.items():
            wrong = next((r['tid'] for r in turns if not r['arms']['native']['label']['ts']), None)
            if wrong is not None and d in touched:
                direct += touched[d] <= wrong
                too_late += touched[d] > wrong
        addressability[name] = dict(dialogues=len(touched), could_reach_first_error=direct,
                                    too_late=too_late)
    body = dict(dialogues=len(ids), databases=len({r['db'] for r in rows}), turns=len(rows),
                totals=summaries, pairs={f'{a}-{b}': count_pairs(grouped, a, b) for a,b in CONTRASTS},
                messages=flags, kinds=operation, sources=sources, addressability=addressability,
                costs=costs, diversity={a: dict(d, mean_entropy=d['entropy']/d['valid_rounds']
                                                if d['valid_rounds'] else 0) for a,d in diversity.items()})
    write(HERE / f'rows_{ds}.json', rows)
    write(HERE / f'results_{ds}.json', body)
    print(ds, body['totals'], body['messages'], flush=True)


if __name__ == '__main__':
    run(DS)
