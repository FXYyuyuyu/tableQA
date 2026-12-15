"""Estimate a richer cross-turn packet without changing the frozen online policy."""
from collections import Counter, defaultdict
import json
import re
import sys

from run543 import EXPS, HERE, read, write
from evidence543 import CARRY, RESET, bound, execute, exp, key, user_text
from checks import phrase

EDIT_DISPLAY = re.compile(r'\b(?:and (?:their|its|the)|also|as well|add|too)\b', re.I)
SAME_RULE = re.compile(r'\b(?:the same (?:way|count|order|criteria|measure|calculation)|'
                       r'(?:ordered|grouped) (?:as before|the same way)|same (?:grouping|sort|metric))\b', re.I)
GRAIN_CHANGE = re.compile(r'\b(?:how many|number of|count|sum|average|minimum|maximum|'
                          r'top|most|least|per|grouped by|each)\b', re.I)


def component(ds, db, sql):
    tree = bound(ds, db, sql)
    if tree is None or execute(ds, db, sql)[0] != 'ok':
        return None
    return dict(tables=tuple(sorted({t.name.casefold() for t in tree.find_all(exp.Table)})),
                projections=tuple(key(x.unalias()) for x in tree.expressions),
                aggregate=tuple(key(x.unalias()) for x in tree.expressions
                                if next(x.find_all(exp.AggFunc), None) is not None),
                group=key(tree.args.get('group')), scope=key(tree.args.get('where')),
                order=key(tree.args.get('order')), limit=key(tree.args.get('limit')))


def disagree(own, peers, evidence, context):
    choices = defaultdict(list)
    for role, peer in peers:
        if peer is None or not set(peer['tables']) & set(own['tables']):
            continue
        evidence_state = tuple(peer[k] for k in evidence)
        if not any(evidence_state):
            continue
        if any(peer[k] != own[k] for k in context):
            continue
        choices[evidence_state].append(role)
    if len(choices) != 1:
        return None
    packet, source = next(iter(choices.items()))
    if packet == tuple(own[k] for k in evidence):
        return None
    return dict(components=dict(zip(evidence, packet)), sources=source)


def audit(ds):
    ids = set(read(HERE / f'plan_{ds}.json')['ids'])
    labels = {(r['did'], r['tid']):r['arms']['P167']
              for r in read(EXPS / 'e523_compact_roster' / f'rows_full_{ds}.json') if r['did'] in ids}
    observed = Counter()
    events = []
    source = EXPS / 'e392_history_factorial' / f'dialogs_{ds}.jsonl'
    with source.open() as stream:
        for d in map(json.loads,stream):
            db, did = d['db'], d['did']
            if did not in ids:
                continue
            previous = None
            first = next((i for i in range(len(d['turns'])) if not labels[did,i]['label']['ts']), None)
            for i, turn in enumerate(d['turns']):
                chains = turn['arms']['independent']['chains']
                q = user_text(chains[5]['question'])
                current = [component(ds,db,chains[k]['pred_sql']) for k in (0,5,6)]
                if previous is not None and previous[1] is not None and not RESET.search(q):
                    change = None
                    axes = ()
                    if EDIT_DISPLAY.search(q) and not GRAIN_CHANGE.search(q):
                        change = 'display_retention'
                        axes = ('aggregate','group','projections')
                    elif CARRY.search(q):
                        change = 'entity_scope'
                        axes = ('scope',)
                    elif SAME_RULE.search(q):
                        change = 'operation_retention'
                        axes = ('aggregate','group','order','limit')
                    if change:
                        observed[change+'/cue'] += 1
                        packet = disagree(previous[1], [('P1',previous[0]),('P7',previous[2])],
                                          axes, ('tables', 'scope') if change != 'entity_scope' else ('tables',))
                        if packet is not None:
                            observed[change+'/novel'] += 1
                            if first is not None and i <= first:
                                observed[change+'/before_first_error'] += 1
                            if current[1] is not None:
                                observed[change+'/diff_current'] += any(
                                    current[1][k] != val for k,val in packet['components'].items())
                            events.append(dict(did=did, turn=i, db=db, q=q, kind=change, packet=packet,
                                               original_ts=labels[did,i]['label']['ts']))
                previous = current
    write(HERE / f'dependency_audit_{ds}.json', dict(counts=observed, packets=events))
    print(ds, observed,flush=True)


if __name__ == '__main__':
    audit(sys.argv[1])
