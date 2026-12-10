"""Audit e479 using raw cluster membership and repaired TS labels."""
import math
from collections import Counter, defaultdict

from common480 import DATASETS, HERE, OLD, chains, execute, groups, operations, read, signature, snapshots, write
from common479 import kind
from e477_components import binding, bound, key, predicates, projection
from sqlglot import exp
from waves import tree


def dimensions(ds, db, sql):
    node = bound(ds, db, sql)
    if node is None:
        return None
    return {
        'filters': tuple(sorted(map(key, predicates(node)))),
        'entity': (binding(node), *(key(node.args.get(c)) for c in ('group','having','order','limit','offset'))),
        'projection': (projection(ds, db, sql), key(node.args.get('distinct'))),
    }


def nested_dimensions(sql):
    node = tree(sql)
    if node is None:
        return None
    selects = list(node.find_all(exp.Select))
    return {
        'filters': tuple(tuple(sorted(map(key,predicates(s)))) for s in selects),
        'entity': tuple((binding(s), *(key(s.args.get(c)) for c in ('group','having','order','limit','offset')))
                        for s in selects),
        'projection': (tuple(key(e.unalias()) for e in node.selects),
                       tuple(key(s.args.get('distinct')) for s in selects)),
    }


def pvalue(wins, losses):
    n = wins + losses
    return min(1, 2 * sum(math.comb(n, i) for i in range(min(wins, losses)+1)) / 2**n)


def audit(ds):
    six = read(OLD/f'six_{ds}.json')['cases']
    paired = {(r['did'],r['tid']):r for r in read(OLD/f'terminal_paired_{ds}.json') if r['target']}
    traces = {d['did']:d for d in snapshots(ds) if d['did'] in {r[0] for r in paired}}
    plan = {r['did']:r for r in read(OLD/f'terminal_cases_{ds}.json')}
    buckets = defaultdict(Counter)
    loss_dims = defaultdict(Counter)
    seven_ties = defaultdict(Counter)
    six_events, terminal_events = [], []
    for r in six:
        did, tid, db, k = (r[field] for field in ('did','tid','db','recipient'))
        row = paired[did,tid]
        record = read(OLD/'terminal_dialogs'/f'{ds}-{did}.json')
        control = record['arms']['control']['sqls']
        changed = control.copy()
        changed[k] = record['arms']['conditions']['sqls'][k]
        six_rank = groups(ds, db, control, [i for i in range(7) if i != k])
        signatures = [signature(ds,db,control[g[0]]) for g in six_rank[:2]]
        margin = len(six_rank[0]) - len(six_rank[1])
        voted = groups(ds, db, changed)
        top_sig = signature(ds,db,changed[voted[0][0]])
        incoming = signature(ds,db,changed[k])
        conforms = incoming in signatures
        prepared = row['coverage']['runner_conditions']
        vote_correct = prepared[voted[0][0]]
        eligible = row['labels']['runner_conditions']['ts']
        slot_correct = prepared[k]
        lead_flags = [prepared[i] for i in six_rank[0]]
        donor_side = signatures.index(incoming) if conforms else None
        tags = operations(chains(traces[did]['turns'][tid]))
        counts = buckets[str(margin)]
        counts['triggers'] += 1
        counts['six_first_slot_ts'] += prepared[six_rank[0][0]]
        counts['seven_first_slot_ts'] += vote_correct
        counts['e479_selector_ts'] += eligible
        counts['receiver_ts_any'] += slot_correct
        counts['receiver_matches_top_two'] += conforms
        counts['matched_receiver_ts'] += conforms and slot_correct
        counts['matched_first_slot_ts'] += conforms and vote_correct
        counts['matched_e479_selector_ts'] += conforms and eligible
        counts['ties_resolved_by_slot'] += len(voted) > 1 and len(voted[0]) == len(voted[1])
        counts['runner_ts_lost_by_slot'] += donor_side == 1 and slot_correct and top_sig != incoming
        counts['runner_ts_lost_by_slot_and_grade'] += donor_side == 1 and slot_correct and not vote_correct and top_sig != incoming
        if conforms:
            if slot_correct != eligible:
                counts['flip_vs_e479_win' if slot_correct else 'flip_vs_e479_loss'] += 1
            if slot_correct != vote_correct:
                counts['flip_vs_slot_win' if slot_correct else 'flip_vs_slot_loss'] += 1
        if len(voted) > 1 and len(voted[0]) == len(voted[1]):
            tie = seven_ties[str(len(voted[0]))]
            tie['all'] += 1
            tie['first_slot_ts'] += vote_correct
            tie['receiver_match'] += conforms
            tie['matched_first_slot_ts'] += conforms and vote_correct
            tie['matched_receiver_ts'] += conforms and slot_correct
            tie['vs_slot_win'] += conforms and slot_correct and not vote_correct
            tie['vs_slot_loss'] += conforms and vote_correct and not slot_correct
        six_events.append(dict(did=did,tid=tid,db=db,margin=margin,
                               before=[len(g) for g in six_rank],after=[len(g) for g in voted],
                               aligns=donor_side,raw_winning_slot=voted[0][0],receiver=k,
                               receiver_ts=slot_correct,slot_ts=vote_correct,live_e479_ts=eligible,
                               first_six_group_flags=lead_flags,tags=tags,old=r['observed_before']))
    for (did,tid), row in paired.items():
        grades = {a:row['labels'][a]['ts'] for a in ('control','conditions','results','runner_conditions')}
        traces_for_turn = chains(traces[did]['turns'][tid])
        tags = operations(traces_for_turn)
        tg = '/'.join(t or '?' for t in tags)
        raw = [c['pred_sql'] for c in traces_for_turn]
        choices = [raw[g[0]] for g in plan[did]['groups']]
        features = [dimensions(ds, row['db'], s) for s in choices]
        level = 'bound' if all(f is not None for f in features) else 'nested_ast'
        structural = features if level == 'bound' else [nested_dimensions(s) for s in choices]
        changed = ([c for c in structural[0] if structural[0][c] != structural[1][c]]
                   if all(f is not None for f in structural) else ['unparsed'])
        statuses = ['win' if grades[a] else 'loss' for a in ('conditions','results','runner_conditions')
                    if grades[a] != grades['control']]
        loss_dims['all']['rows'] += 1
        if statuses:
            terminal_events.append(dict(did=did,tid=tid,db=row['db'],q=row['q'],grades=grades,tags=tags,
                                        dimensions=changed, level=level, profiles=structural, reference=kind(row['q'])))
        for arm in ('conditions','results','runner_conditions'):
            if grades[arm] == grades['control']:
                continue
            side = 'win' if grades[arm] else 'loss'
            for feature in ('all', tg, 'any_scratch' if 'SCRATCH' in tags else 'no_scratch',
                            'both_scratch' if tags == ['SCRATCH','SCRATCH'] else 'not_both_scratch',
                            '+'.join(changed) or 'none', level):
                loss_dims[feature][arm+'_'+side] += 1
            for feature in changed:
                loss_dims['has_'+feature][arm+'_'+side] += 1
    old_audit = dict(six=dict(buckets), six_cases=six_events, seven_ties=seven_ties,
                     terminal=dict(loss_dims), terminal_events=terminal_events,
                     p_conditions=pvalue(loss_dims['all']['conditions_win'],loss_dims['all']['conditions_loss']))
    write(HERE/f'audit_{ds}.json',old_audit)
    print(ds, dict(buckets), {c:loss_dims[c] for c in ('all','any_scratch','both_scratch')},flush=True)


if __name__ == '__main__':
    for ds in DATASETS:
        audit(ds)
