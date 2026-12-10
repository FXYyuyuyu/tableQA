"""Hindsight diagnostic: give the verifier an oracle nomination of a candidate's fields."""
import sys
from collections import Counter
from run import BASE, HERE, apply_edit, base_slots, json, observed, parse, read, sources


def census(ds, split):
    rows = read(BASE/f'features_{split}_{ds}.json')
    _, base, pool, _ = sources(ds, split)
    totals = Counter()
    for i,(r,slot) in enumerate(zip(rows,base_slots(ds,split,rows))):
        if not r['tid']:
            continue
        current = pool[i]['sqls']
        y = r['base'] if slot is None else r['flags'][slot]
        alternatives = [s for s,flag in zip(current,r['flags']) if bool(flag) != bool(y)]
        if not alternatives:
            continue
        kind = 'risk' if y else 'rescue'
        totals[kind] += 1
        parents = [pool[i-1]['sqls'][g['slots'][0]] for g in rows[i-1]['g'][:2]]
        inc = base[i]['sql'] if slot is None else current[slot]
        db = r['db']
        parsed = parse(ds,db,inc)
        hits = set()
        for s in set(alternatives):
            p = parse(ds,db,s)
            if not parents or not p:
                continue
            expected = observed(ds,db,s)
            incumbent_observed = observed(ds,db,inc)
            same_fields = bool(parsed and parsed[1] == p[1])
            if expected and incumbent_observed and same_fields and expected != incumbent_observed:
                hits.add('same_fields_different_rows')
            if expected is None or (parsed and parsed[1]==p[1] and observed(ds,db,inc)==expected):
                continue
            edits = [apply_edit(ds,db,prior,p[1],False) for prior in parents]
            agrees = [bool(edit and observed(ds,db,edit)==expected) for edit in edits]
            if agrees[0]:
                hits.add('first')
            if all(agrees):
                hits.add('consensus')
                if same_fields:
                    hits.add('consensus_same_fields')
                if len(parents)==2:
                    hits.add('two_distinct')
        totals.update(kind+'_'+k for k in hits)
    (HERE/f'ceiling_{split}_{ds}.json').write_text(json.dumps(totals,indent=2)+'\n')
    print(ds,split,totals)

if __name__=='__main__':
    census(*sys.argv[1:])
