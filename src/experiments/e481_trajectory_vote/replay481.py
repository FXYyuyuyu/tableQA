"""Isolate the preceding execution vote from all static slot reliability weights."""
import argparse
import pickle
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXPS = HERE.parent
sys.path.insert(0, str(EXPS/'e480_evidence_arbitration'))
from score480 import ARCHIVE, ARGS, DATASETS, ROOT, V, chains, frozen_system, count_pairs, mirror, raw_metrics, read, score_job, signature, snapshots, sqls, submit, write
from common479 import kind

# Each pair represents exact integer vote units for agreement and dissent.
ARMS = {
    'base': None,
    'placebo': (1, 1, False, False),
    'trajectory': (5, 4, False, False),          # Equivalent to adding 0.25 to each agreeing vote.
    'half': (2, 1, False, False),
    'gated': (5, 4, True, False),
    'gated_quarter': (4, 1, True, False),        # Stress test of flips across a one-vote lead.
    'gated_native': (5, 4, True, True),
}


def frame(ds, row, submitted, mode, system):
    numbers = [c['slot'] for c in row['cands']]
    if mode[-1]:
        answer = signature(ds,row['db'],submitted)
        previous = [signature(ds,row['db'],c['raw']) for c in row['cands']]
        nonempty = bool(answer and answer[1])
    else:
        answer = (system.exq(submitted,row['db']) or {}).get('sig')
        previous = [(system.exq(c['sql'],row['db']) or {}).get('sig') for c in row['cands']]
        nonempty = bool(answer and answer[0])
    agreeing = {k for k,s in zip(numbers,previous) if answer is not None and s == answer}
    dissent = {k for k,s in zip(numbers,previous) if answer is not None and s is not None and s != answer}
    return agreeing, dissent, nonempty


def choose(row, default, mode, previous, system, proved, *, min_support=5):
    if not previous or mode is None:
        return default, 'first'
    agreeing, dissent, nonempty = previous
    positive, discounted, guarded, _ = mode
    if not agreeing or len(agreeing) == len(row['cands']):
        return default, 'uniform'
    if guarded and (not nonempty or len(agreeing) < min_support or not dissent):
        return default, 'weak_anchor'
    if proved:
        return default, 'typed_contract'
    groups = defaultdict(list)
    for c in row['cands']:
        observed = system.exq(c['sql'],row['db'])
        if observed is not None and (not guarded or observed['n']):
            groups[observed['sig']].append(c)
    current = next((g for g in groups.values() if default in g),None)
    if current is None or len(groups) < 2:
        return default, 'one_or_unavailable_cluster'
    if len(current) != max(map(len,groups.values())):
        return default, 'original_override'
    def tally(g):
        if guarded:
            return sum(discounted if c['slot'] in dissent else positive for c in g)
        return sum(positive if c['slot'] in agreeing else discounted for c in g)
    if guarded:
        options = [g for g in groups.values() if len(g) >= len(current)-1]
    else:
        options = list(groups.values())
    other = max(options,key=lambda g:(tally(g),len(g),-g[0]['slot']))
    if tally(other) <= tally(current):
        return default, 'kept'
    new = system.select(dict(row,cands=other),prune=False,use_route=False)
    return new, 'switched'


def prepare(ds, table, system, cache):
    data = read(EXPS/'e383_baseline_interface'/f'pool_{ds}_scoped_values.json')
    trace = {d['did']:d for d in snapshots(ds)}
    assert len(data) == len(table)
    rows = []
    for r,old in zip(data,table):
        did,tid,db = (r[k] for k in ('did','tid','db'))
        group = chains(trace[did]['turns'][tid])
        assert (did,tid,db) == (old['did'],old['tid'],old['db'])
        assert all(s['question'] == r['q'] for s in group)
        candidates = []
        for k,raw in enumerate(sqls(group)):
            obj = cache[ds,raw,r['gold'],db]['value']
            assert old['sqls'][k] == obj['sql']
            for s,x in obj['executions'].items():
                system._E[db,s] = x
            candidates.append(dict(slot=k,raw=raw,sql=obj['sql'],r4=obj['r4']))
        rows.append(dict(r,cands=candidates))
    system.set_ctx(rows)
    return rows


def audit_reliability(ds, rows, table, system):
    result = defaultdict(Counter)
    for i,(r,ref) in enumerate(zip(rows,table)):
        if not r['tid']:
            continue
        before, old = rows[i-1],table[i-1]
        assert before['did'] == r['did'] and before['tid'] + 1 == r['tid']
        for method, native in (('native',True),('repaired',False)):
            agreeing, dissent, nonempty = frame(ds,before,old['selected'],(5,4,True,native),system)
            if not agreeing or not dissent:
                continue
            anchors = ('all','anchor_correct' if old['labels']['ts'] else 'anchor_wrong')
            if len(agreeing) >= 5 and nonempty:
                anchors += ('strong_anchor','strong_anchor_correct' if old['labels']['ts'] else 'strong_anchor_wrong')
            truth = ref['correct']
            for name in anchors:
                c = result[f'{method}/{name}']
                a,b = sum(truth[k] for k in agreeing),sum(truth[k] for k in dissent)
                c.update(rounds=1, agree_total=len(agreeing),agree_correct=a,
                         dissent_total=len(dissent),dissent_correct=b,
                         within_round_gap_sum=a/len(agreeing)-b/len(dissent))
    return result


def replay(ds, rows, table, system):
    base = read(ARCHIVE/f'selected_{ds}_independent.json')
    output = [dict(did=r['did'],tid=r['tid'],db=r['db'],q=r['q'],gold=r['gold'],
                   arms={},coverage=dict.fromkeys(ARMS,ref['correct']))
              for r,ref in zip(rows,table)]
    ledgers = {a:V.C.Selector(system) for a in ARMS}
    histories = {a:None for a in ARMS}
    states = histories.copy()
    for i,(r,ref,old,out) in enumerate(zip(rows,table,base,output)):
        if not r['tid']:
            histories = dict.fromkeys(ARMS)
            states = dict.fromkeys(ARMS)
        db = r['db']
        path = ROOT/'data'/ds/'database'/db/(db+'.sqlite')
        # Every arm runs the original contracts against its own selected history.
        # Identical contracts for the same row share the original selector result.
        repeated = {}
        for arm,mode in ARMS.items():
            selector = ledgers[arm]
            selector.index = i
            contract = selector.ledger.get(str(r['did']))
            for prior,values in repeated.values():
                if prior == contract:
                    original, proposed, proved = values
                    break
            else:
                start = len(selector.events)
                original = selector.choose(r)
                proposed = selector.ledger[str(r['did'])]
                proved = len(selector.events) > start
            repeated[arm] = (contract,(original,proposed,proved))
            chosen, reason = choose(r,original,mode,histories[arm],system,proved)
            selector.ledger[str(r['did'])] = (proposed if chosen == original
                         else V.C.T.contract(chosen['sql'],db,r['q']))
            final, states[arm], _ = submit(r['q'],chosen['sql'],path,states[arm])
            if arm == 'base':
                assert (chosen['sql'],chosen['slot'],final) == (old['sql'],old['slot'],ref['selected'])
            elif not r['tid'] or arm == 'placebo':
                assert final == ref['selected']
            anchor = histories[arm]
            out['arms'][arm] = dict(chosen=final,slot=chosen['slot'],decision=reason,
                                    anchor_votes=len(anchor[0]) if anchor else None)
            if mode:
                histories[arm] = frame(ds,r,final,mode,system)
    return output


def evaluate(ds, system, cache):
    table = list(mirror(ds))
    rows = prepare(ds,table,system,cache)
    reliability = audit_reliability(ds,rows,table,system)
    output = replay(ds,rows,table,system)
    lookup, tasks = {}, set()
    for r,old in zip(output,table):
        key = ('train',ds,r['db'],old['selected'],r['gold'])
        lookup[key] = old['labels']
        tasks.update(('train',ds,r['db'],a['chosen'],r['gold']) for a in r['arms'].values())
    with ProcessPoolExecutor(6) as pool:
        lookup.update(pool.map(score_job,sorted(tasks-lookup.keys()),chunksize=2))
    decisions = {a:Counter() for a in ARMS if a != 'base'}
    def context(rows,i):
        if rows[i]['tid']:
            prev = rows[i-1]
            return 'anchor_correct' if prev['labels']['base']['ts'] else 'anchor_wrong'
        return 'first'
    for i,r in enumerate(output):
        r['labels'] = {a:lookup['train',ds,r['db'],arm['chosen'],r['gold']] for a,arm in r['arms'].items()}
        if not r['tid']:
            continue
        group = context(output,i)
        for a,c in decisions.items():
            c[r['arms'][a]['decision']] += 1
            base = r['labels']['base']['ts']
            current = r['labels'][a]['ts']
            if base != current:
                direction = 'win' if current else 'loss'
                self_anchor = output[i-1]['labels'][a]['ts']
                c[f'{group}_{direction}'] += 1
                c[f"self_anchor_{'correct' if self_anchor else 'wrong'}_{direction}"] += 1
                c[f"{'open_reference' if kind(r['q']) != 'other' else 'other'}_{direction}"] += 1
    contrasts = {a:count_pairs(output,a,'base') for a in decisions}
    scores = {a:raw_metrics(output,[r['labels'][a] for r in output]) for a in ARMS}
    changed = [r for r in output if len({a['chosen'] for a in r['arms'].values()}) > 1]
    write(HERE/f'report_{ds}.json',dict(scores=scores,contrasts=contrasts,decisions=decisions,
                                       proxy_reliability=reliability,cases=changed))
    print(ds,'verified and scored',len(output),[(a,c['metrics']['QM-ts'],c['metrics']['IM-ts'])
                                                for a,c in contrasts.items()],flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('ds',choices=(*DATASETS,'all'))
    arg = p.parse_args(ARGS)
    system = frozen_system()
    cache = pickle.loads((ARCHIVE/'candidate_cache.pkl').read_bytes())
    for ds in (DATASETS if arg.ds == 'all' else (arg.ds,)):
        evaluate(ds,system,cache)
