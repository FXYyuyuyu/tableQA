"""Typed differences in the running queries, with anchored earlier evidence."""
import hashlib
import sys
from pathlib import Path

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'e531_reconstructed'))
from evidence import execute, fields, request_text, REFERENCE, RESET, mention

KEYS=('where','group','having','order','limit','offset')
PRESERVE={'sources','joins','where','group','having','order','limit','projection','distinct'}
def sql_text(node):
    return node.sql(dialect='sqlite',normalize=True) if node is not None else None

def contract(sql):
    try:
        tree=sqlglot.parse_one(sql,read='sqlite')
    except SqlglotError:
        return {}
    if not isinstance(tree,exp.Select):
        return {}
    info={k:sql_text(tree.args.get(k)) for k in KEYS}
    info['projection']=[sql_text(p.unalias()) for p in tree.expressions]
    info['sources']=sorted({t.name.lower() for t in tree.find_all(exp.Table)})
    info['joins']=[dict(kind=j.side or j.kind or 'inner',key=sql_text(j.args.get('on'))) for j in tree.find_all(exp.Join)]
    info['distinct']=bool(tree.args.get('distinct'))
    return info

def compact(value):
    return value if len(str(value))<=410 else str(value)[:410]+'…'

def probe_execution(ds,db,sqls):
    from contextlib import closing
    probe_dir=Path(__file__).resolve().parents[1]/'e487_causal_pruning'
    if str(probe_dir) not in sys.path:
        sys.path.insert(0,str(probe_dir))
    from probe487 import bag,generator
    gen=generator(ds)
    literals=gen.sql_literals(sqls)
    contrasts=[]
    for seed in range(2):
        with closing(gen.build(db,literals,f'532-counterfactual-{ds}-{db}-{seed}')) as con:
            observed=[bag(con,s) for s in sqls]
        if any(x is None for x in observed):
            continue
        if len(set(observed))>1 and any(len(x[1]) for x in observed):
            groups = {item: i+1 for i,item in reversed(list(enumerate(observed)))}
            contrasts.append([
                dict(row_count=len(rows),column_count=n,unique_rows=len(set(rows)),
                     result_group=groups[(n,rows)])
                for n,rows in observed
            ])
    return contrasts


def route(ds,db,did,tid,question,earlier,sqls,prev,*,probe=False):
    results=[execute(ds,db,s) for s in sqls]
    valid=[i for i,r in enumerate(results) if r[0] in ('ok','empty')]
    if len(valid)<2:
        return None
    # Empty signatures include column names. A difference in the answer shape
    # remains visible even if both candidate executions are empty.
    detail={i:contract(sqls[i]) for i in valid}
    valid=[i for i in valid if detail[i]]
    if len(valid)<2:
        return None
    sigs={results[i][1] for i in valid}
    if len(sigs)==1 and not probe:
        return None
    keys=set.intersection(*(set(detail[i]) for i in valid))
    shared={k:detail[valid[0]][k] for k in sorted(keys)
            if all(detail[i][k]==detail[valid[0]][k] for i in valid)}
    changed={k for k in keys if k not in shared}
    if not changed & PRESERVE:
        return None
    order=sorted(valid,key=lambda i:hashlib.sha256(f'532/{ds}/{did}/{tid}/{i}'.encode()).digest())
    letters='ABC'
    contrasts=[]
    if len(sigs)==1:
        contrasts=probe_execution(ds,db,[sqls[i] for i in order])
        if not contrasts:
            return None
    q=request_text(question)
    cards={}
    for letter,i in zip(letters,order):
        execution=results[i]
        cards[letter]=dict(
            roles={k:compact(detail[i][k]) for k in sorted(changed)},
            rows=len(execution[1][1]), sample=execution[2][:2],
            bound_fields=sorted(fields(ds,db,sqls[i]))[:12])
    info=dict(common={k:compact(v) for k,v in shared.items() if k in PRESERVE and v}, interpretations=cards)
    if contrasts:
        info['synthetic_tests']=[
            dict(zip(letters,test)) for test in contrasts
        ]
        info['synthetic_tests_note']='Counts here come from synthetic databases of the same schema. They expose distinct semantics and are not asserted facts about the original data.'
    if prev and REFERENCE.search(q) and not RESET.search(q):
        prior=[]
        for letter,i in zip(letters,order):
            if execute(ds,db,prev[i])[0]!='ok':
                continue
            old=contract(prev[i])
            if not old:
                continue
            now=detail[i]
            kept={k:compact(old[k]) for k in ('where','group','having','order','limit') if old[k] and old[k]==now[k]}
            if kept:
                prior.append(dict(interpretation=letter,retained_components=kept))
        if prior:
            info['previous_question']=earlier
            info['retention']=prior
    return info,dict(zip(letters,order)),len(sigs),len(valid)
