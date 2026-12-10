"""Score complete paired dialogues and replay the two P2 arbitration policies."""
import argparse
import math
import pickle
import sys
from types import ModuleType
from collections import Counter
from itertools import combinations
from concurrent.futures import ProcessPoolExecutor

from common480 import (ARMS, DATASETS, EXPS, HERE, RECEIVER, ROOT, chains,
                       groups, read, signature, snapshots, sqls, write)
from common479 import mirror

ARGS = sys.argv[1:]
sys.path.insert(0, str(EXPS/'e477_seven_call_evidence'))
from score_trial477 import count_pairs, raw_metrics, score_job
from selection import E, V, submit

ARCHIVE = EXPS/'e392_history_factorial'
VARIANTS = {'archive': ('archive', None), 'control': ('control', None),
            'current': ('current', None), 'previous': ('previous', None),
            'control_tie': ('control', 'tie'), 'control_close': ('control', 'close'),
            'current_tie': ('current', 'tie'), 'previous_tie': ('previous', 'tie'),
            'current_close': ('current', 'close'), 'previous_close': ('previous', 'close')}


def frozen_system():
    # Load the historical AST definitions without replaying their old dev report.
    if 'ast_v2' not in sys.modules:
        path = EXPS/'e081_contrastive'/'ast_v2.py'
        module = ModuleType('ast_v2')
        module.__file__ = str(path)
        definitions, marker, _ = path.read_text().partition('\nfor r in R:\n')
        assert marker
        exec(compile(definitions,str(path),'exec'),module.__dict__)
        sys.modules[module.__name__] = module
    # selection.E sets the original train options before importing the selector.
    import sel
    assert sel.UGROUND and sel.IXP and list(sel.SIGN) == [-1, 1, 0, -1, -1, 1]
    return sel


def candidate_inputs(ds, meta, generated):
    inputs, jobs = [], set()
    trace = {d['did']: d for d in snapshots(ds) if d['did'] in generated}
    outputs = {did: {r['tid']: r for r in d['turns']} for did, d in generated.items()}
    for index, row in enumerate(meta):
        did, tid, db = (row[k] for k in ('did','tid','db'))
        if did not in trace:
            continue
        native = chains(trace[did]['turns'][tid])
        assert trace[did]['db'] == db and all(c['question'] == row['q'] for c in native)
        archived = sqls(native)
        event = outputs[did].get(tid)
        sequences = {name: list(archived) for name in ('archive', *ARMS)}
        if event:
            for arm in ARMS:
                sequences[arm][RECEIVER] = event['arms'][arm]['sql']
        for seq in sequences.values():
            jobs.update((ds,s,row['gold'],db) for s in seq)
        inputs.append((index, row, event, sequences))
    return inputs, jobs


def pick_cluster(ds, row, raw, chosen, mode, system, event):
    if not event or not event['gate']:
        return chosen, None
    db = row['db']
    side = signature(ds, db, raw[RECEIVER])
    peers = event['gate']['groups']
    options = [signature(ds,db,raw[g[0]]) for g in peers]
    if side not in options:
        return chosen, 'new_or_invalid'
    if mode == 'tie':
        ranked = groups(ds,db,raw)
        if len(ranked) < 2 or len(ranked[0]) != len(ranked[1]):
            return chosen, 'no_seven_tie'
        if {signature(ds,db,raw[g[0]]) for g in ranked[:2]} != set(options):
            return chosen, 'other_seven_tie'
    # Honor the selector's normal repaired representation of the raw group.
    # Decline if repair splits a raw candidate away from every original peer.
    new = row['cands'][RECEIVER]
    execution = system.exq(new['sql'], db)
    old = system.exq(chosen['sql'], db)
    if execution is None or old is None:
        return chosen, 'invalid_repaired_execution'
    if execution['sig'] == old['sig']:
        return chosen, 'same_repaired_cluster'
    exemplar_sigs = []
    for g in peers:
        stable = [system.exq(row['cands'][k]['sql'],db) for k in g]
        exemplar_sigs.append({r['sig'] for r in stable if r is not None})
    if execution['sig'] not in exemplar_sigs[options.index(side)] or old['sig'] not in set.union(*exemplar_sigs):
        return chosen, 'repair_or_contract_changed'
    win = []
    for c in row['cands']:
        x = system.exq(c['sql'],db)
        if x is not None and x['sig'] == execution['sig']:
            win.append(c)
    return system.stage2(win, db, ctx=row.get('ctx')), 'arbitrated'


def replay(ds, inputs, jobs, canon):
    system = frozen_system()
    cache = pickle.loads((ARCHIVE/'candidate_cache.pkl').read_bytes())
    prepared_path = HERE/f'prepared_{ds}.pkl'
    prepared_new = pickle.loads(prepared_path.read_bytes()) if prepared_path.exists() else {}
    cache.update(prepared_new)
    empty = next(v for (_,s,_,_),v in cache.items() if s == '' and not v['error'])
    assert empty['value']['sql'] == '' and empty['value']['executions'] == {'': None}
    for k in jobs-cache.keys():
        if not k[1]:
            cache[k] = empty
    missing = sorted(jobs-cache.keys())
    print(ds,'new candidate evaluations',len(missing),flush=True)
    if missing:
        with ProcessPoolExecutor(6, initializer=E.B.init_worker) as pool:
            for key, entry in pool.map(E.job_worker, missing, chunksize=2):
                assert not entry['error'], (key, entry['error'])
                prepared_new[key] = entry
        cache.update(prepared_new)
        E.save_cache(prepared_path,prepared_new)
    output = {i: dict(r, event=t, arms={}) for i, r, t, _ in inputs}
    prepared = {}
    for name in ('archive', *ARMS):
        rows = []
        for index, row, _, raw in inputs:
            cands = []
            for k, query in enumerate(raw[name]):
                p = cache[ds,query,row['gold'],row['db']]['value']
                for s, x in p['executions'].items():
                    system._E[row['db'],s] = x
                cands.append(dict(slot=k,raw=query,sql=p['sql'],r4=p['r4']))
            rows.append(dict(row,cands=cands))
        prepared[name] = rows
    for arm, (name, policy) in VARIANTS.items():
        active = prepared[name]
        system.set_ctx(active)
        selector = V.C.Selector(system)
        for (index, _, event, raw), row in zip(inputs, active):
            db = row['db']
            if not row['tid']:
                state = None
            selector.index = index
            chosen = selector.choose(row)
            reason = None
            if policy:
                selected, reason = pick_cluster(ds,row,raw[name],chosen,policy,system,event)
                if selected['sql'] != chosen['sql']:
                    selector.ledger[str(row['did'])] = V.C.T.contract(selected['sql'],db,row['q'])
                    chosen = selected
            database = ROOT/'data'/ds/'database'/db/(db+'.sqlite')
            final, state, _ = submit(row['q'],chosen['sql'],database,state)
            if arm == 'archive':
                assert final == canon[index]['sql'], (ds,index,row['did'],row['tid'])
            output[index]['arms'][arm] = dict(chosen=final, slots=[c['sql'] for c in row['cands']], policy=reason)
        print(ds,arm,'replayed',flush=True)
    return output


def diversity(ds, rows, scope):
    output = {}
    for arm in ('archive', *ARMS):
        unresolved, sum_entropy, covered, same_wrong, mismatch = 0, 0.0, 0, 0, 0
        for r in rows:
            if not scope(r):
                continue
            unresolved += 1
            truth = r['coverage'][arm]
            queries = r['arms'][arm]['slots']
            signatures = [signature(ds,r['db'],s) for s in queries]
            counts = Counter(x for x in signatures if x is not None)
            total = sum(counts.values())
            sum_entropy -= sum((n/total)*math.log2(n/total) for n in counts.values())
            covered += any(truth)
            for j,k in combinations(range(len(queries)),2):
                if not (truth[j] and truth[k]):
                    mismatch += 1
                    same_wrong += (not truth[j] and not truth[k] and signatures[j] is not None
                                   and signatures[j] == signatures[k])
        if unresolved:
            output[arm] = dict(n=unresolved,coverage=covered,all_wrong=unresolved-covered,
                               mean_result_entropy=sum_entropy/unresolved,
                               same_wrong_pair_fraction=same_wrong/mismatch if mismatch else None)
    return output


def comparisons(rows):
    contrasts = [('control','archive'), ('current','control'), ('previous','control'),
                 ('previous','current'), ('current_tie','current'), ('previous_tie','previous'),
                 ('current_close','current'), ('previous_close','previous'),
                 ('current_tie','control'), ('previous_tie','control'),
                 ('current_close','control'), ('previous_close','control'),
                 ('control_tie','control'), ('control_close','control'),
                 ('current_tie','control_tie'), ('current_close','control_close'),
                 ('previous_tie','current_tie'), ('previous_close','current_close'),
                 ('current','archive'), ('previous','archive')]
    result = {}
    for a,b in contrasts:
        diff = count_pairs(rows,a,b)
        w,l = diff['metrics']['IM-ts']
        n = w+l
        diff['im_ts_exact_p'] = min(1.,2*sum(math.comb(n,i) for i in range(min(w,l)+1))/2**n)
        result[f'{a}-{b}'] = diff
    return result


def score(ds, partial=False):
    plan = read(HERE/f'plan_{ds}.json')['dialogues']
    generated = {}
    for row in plan:
        did = row['did']
        f = HERE/'dialogs'/f'{ds}-{did}.json'
        if f.exists():
            generated[did] = read(f)
        elif not partial:
            raise FileNotFoundError(f)
    meta = read(EXPS/'e383_baseline_interface'/f'pool_{ds}_scoped_values.json')
    canon = read(EXPS/'e422_observed_exclusion'/f'paired_train_{ds}.json')
    inputs, jobs = candidate_inputs(ds, meta, generated)
    assert inputs
    output = replay(ds,inputs,jobs,canon)
    table = list(mirror(ds))
    changed_jobs, labels = set(), {}
    for i, r in output.items():
        old = table[i]
        ref = r['arms']['archive']
        assert ref['chosen'] == old['selected'] and ref['slots'] == old['sqls']
        def key(s):
            return ('train',ds,r['db'],s,r['gold'])
        labels[key(old['selected'])] = old['labels']
        for v in r['arms'].values():
            changed_jobs.add(key(v['chosen']))
            changed_jobs.update(key(s) for k,s in enumerate(v['slots']) if s != ref['slots'][k])
    with ProcessPoolExecutor(6) as pool:
        labels.update(pool.map(score_job,sorted(changed_jobs-labels.keys()),chunksize=2))
    all_rows, requests = [], {a: Counter() for a in ARMS}
    for i, old in enumerate(table):
        if i not in output:
            all_rows.append(dict(old,event=None,arms={a:dict(chosen=old['selected']) for a in VARIANTS},
                                 labels={a:old['labels'] for a in VARIANTS},coverage={a:old['correct'] for a in VARIANTS}))
            continue
        r = output[i]
        def grade(s):
            return labels['train',ds,r['db'],s,r['gold']]
        r['labels'] = {a:grade(v['chosen']) for a,v in r['arms'].items()}
        r['coverage'] = {a:[old['correct'][k] if s == old['sqls'][k] else grade(s)['ts']
                            for k,s in enumerate(v['slots'])] for a,v in r['arms'].items()}
        if r['event']:
            for a in ARMS:
                requests[a][r['event']['arms'][a]['request']] += 1
        all_rows.append(r)
    prior = {x['did']: min((g['tid'] for g in x['turns'] if g['prior']),default=float('inf')) for x in plan}
    new = {x['did'] for x in plan if not x['previously_called']}
    old = {x['did'] for x in plan if x['previously_called']}
    strata = {
        'previous_generated': lambda r: r['event'] and r['event']['gate'] and r['event']['gate']['prior'],
        'after_previous_first': lambda r: r['tid'] > prior.get(r['did'],float('inf')),
        'after_previous_ungated': lambda r: r['tid'] > prior.get(r['did'],float('inf')) and r['event'] and not r['event']['gate'],
        'current_generated': lambda r: r['event'] and r['event']['gate'],
        'suffix_ungated': lambda r: r['event'] and not r['event']['gate'],
    }
    stages = {}
    for label, test in strata.items():
        members = [r for r in all_rows if test(r)]
        def pairs(a,b,slots=False):
            outcomes = ([(r['coverage'][a][RECEIVER],r['coverage'][b][RECEIVER]) for r in members] if slots else
                        [(r['labels'][a]['ts'],r['labels'][b]['ts']) for r in members])
            return [sum(x>y for x,y in outcomes),sum(x<y for x,y in outcomes)]
        stages[label] = dict(n=len(members), previous_current=pairs('previous','current'),
                             previous_current_P2=pairs('previous','current',True),
                             current_control=pairs('current','control'),
                             current_control_P2=pairs('current','control',True))
    diag = {a:dict(Counter(r['arms'][a].get('policy') for r in all_rows if r['arms'][a].get('policy')))
            for a, (_,mode) in VARIANTS.items() if mode}
    usage = {}
    keys = set().union(*requests.values())
    for key in keys:
        usage[key] = read(HERE/'requests'/ds/(key+'.json'))['usage']
    cost = {a:dict(logical_p2_calls=sum(xs.values()),unique=len(xs),
                   **{token:sum(usage[key][token]*n for key,n in xs.items())
                      for token in ('prompt_tokens','completion_tokens')})
            for a,xs in requests.items()}
    dispositions = {}
    for a,b in [('current','control'),('previous','current'),('previous','control')]:
        c = Counter()
        for r in all_rows:
            if not r['event']:
                continue
            prior, after = r['labels'][b]['ts'],r['labels'][a]['ts']
            c['p2_wins'] += r['coverage'][a][RECEIVER] > r['coverage'][b][RECEIVER]
            c['p2_losses'] += r['coverage'][a][RECEIVER] < r['coverage'][b][RECEIVER]
            if prior != after:
                label = 'wins' if after else 'losses'
                c[label+'_pool_still_covered'] += any(r['coverage'][a]) and any(r['coverage'][b])
                c[label+'_coverage_changed'] += any(r['coverage'][a]) != any(r['coverage'][b])
        dispositions[f'{a}-{b}'] = c
    report = dict(generated=len(generated), requests=cost,
                  unique_requests=len(keys), stages=stages, decisions=diag, dispositions=dispositions,
                  diversity=diversity(ds,all_rows,strata['current_generated']),
                  scores={a:raw_metrics(all_rows,[r['labels'][a] for r in all_rows]) for a in VARIANTS},
                  all=comparisons(all_rows),
                  new_dialogues=comparisons([r for r in all_rows if r['did'] in new]),
                  never_called_before=comparisons([r for r in all_rows if r['did'] not in old]))
    prefix = 'partial_' if partial else ''
    write(HERE/f'{prefix}report_{ds}.json',report)
    write(HERE/f'{prefix}paired_{ds}.json',all_rows)
    print(ds,report['generated'],stages,flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('ds',choices=DATASETS)
    p.add_argument('--partial',action='store_true')
    args = p.parse_args(ARGS)
    score(args.ds,args.partial)
