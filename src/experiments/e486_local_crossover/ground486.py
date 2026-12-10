"""A language model identifies the scope and projection; an AST compiler owns the SQL."""
import json
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import httpx
from local486 import (HERE, bind_col, cited, execute, groups, identity, key, last_request, literal,
                      mirror, predicates, project, simple, sources, words, write)
from run484 import read, waves

INSTRUCTION = """Resolve only a projection edit of the preceding turn's row population. Return exactly one JSON object, not SQL. If the current user ONLY changes which columns are displayed while keeping precisely the same population, return {"table":"physical table of the requested columns","fields":["physical_column"],"scope_quote":"exact excerpt of previous question identifying population","edit_quote":"exact excerpt of current request supporting fields"}. Include all requested output columns in order. If a filter, aggregation, sorting, member scope or topic changes, two interpretations fit, or a field is unsupported, return {}. Suggestions, if present, are fragments from independent candidate histories and may be wrong."""


def build(ds):
    hist=[]
    opt=[]
    census=Counter()
    for r in mirror(ds):
        q=last_request(r['q'])
        if not r['tid']:
            hist=[]
        if hist:
            gs=groups(ds,r['db'],r['sqls'])
            if len(gs)>1 and (len(gs[0])-len(gs[1])<=2 or execute(ds,r['db'],r['sqls'][gs[0][0]])[0]=='empty'):
                census['disputes']+=1
                candidates=offers(ds,r['db'],old,r['sqls'],gs,hist,q)
                if candidates:
                    opt.append(dict(did=r['did'],tid=r['tid'],db=r['db'],questions=hist+[q],products=candidates))
        old=r['sqls']
        hist=hist+[q]
    write(HERE/f'ground_plan_{ds}.json',opt)
    print(ds,census,'requests per arm',len(opt),flush=True)


def offers(ds,db,old,now,gs,history,q):
    by_slot={k:simple(ds,db,now[k]) for g in gs[:2] for k in g}
    def shape(n):
        return tuple((x.table.lower(),x.name.lower()) for x in project(n))
    shapes=[{shape(by_slot[k]) for k in g if by_slot[k] is not None} for g in gs[:2]]
    if not all(shapes) or len(set.union(*shapes))<2:
        return []
    products={}
    for i,s in enumerate(old):
        p=simple(ds,db,s)
        if p is None or execute(ds,db,s)[1] is None:
            continue
        scope=sources(p)
        filters=[(a.left.name.lower(),a.right.this) for a in predicates(p)]
        if any(not any(literal(v,h) for h in history) for _,v in filters):
            continue
        for j,n in by_slot.items():
            if n is None or i==j:
                continue
            cols=[bind_col(ds,db,scope,c) for c in project(n)]
            if any(c is None for c in cols) or len({c.table for c in cols})!=1:
                continue
            # A newly requested literal is evidence against a pure projection edit.
            if any(literal(a.right.this,q) and a.right.this not in {v for _,v in filters} for a in predicates(n)):
                continue
            child=p.copy()
            child.set('expressions',cols)
            if identity(child)==identity(p):
                continue
            s_new=child.sql(dialect='sqlite')
            if execute(ds,db,s_new)[1] is None:
                continue
            note=dict(source_tables=scope,source_filters=filters,
                      previous_display=[c.name.lower() for c in project(p)])
            signature=identity(child)
            item=products.setdefault(signature,dict(table=cols[0].table.lower(),fields=[c.name.lower() for c in cols],
                                                    sql=s_new,witnesses=[]))
            item['witnesses'].append(dict(prior=i,current=j,note=note))
    return list(products.values())


def decode(text,r):
    try:
        x=json.loads(re.sub(r'^\s*```(?:json)?|```\s*$','',text.strip(),flags=re.I))
        table=x['table'].casefold()
        fields=[v.casefold() for v in x['fields']]
        prev,edit=(x[k].strip().casefold() for k in ('scope_quote','edit_quote'))
    except (KeyError,ValueError,TypeError,AttributeError):
        return None,'abstained_or_invalid'
    if not prev or not edit or prev not in r['questions'][-2].casefold() or edit not in r['questions'][-1].casefold():
        return None,'unverified_quote'
    if not fields or not all(cited(f,edit) for f in fields):
        return None,'unverified_fields'
    options=[]
    for item in r['products']:
        if item['fields']!=fields:
            continue
        if any(any(cited(t,prev) for t in w['note']['source_tables']+w['note']['previous_display']) or
               any(literal(v,prev) for _,v in w['note']['source_filters']) for w in item['witnesses']):
            options.append(item)
    # A model-selected table does not break a tie between two grounded entities.
    if len(options)!=1 or options[0]['table']!=table:
        return None,'ambiguous_or_unbound'
    return options[0]['sql'],'verified'


def run(ds):
    plan=read(HERE/f'ground_plan_{ds}.json')
    (HERE/'ground_events').mkdir(exist_ok=True)
    (HERE/'waves_requests'/ds).mkdir(parents=True,exist_ok=True)
    waves.HERE=HERE
    with httpx.Client(timeout=240,trust_env=False) as client:
        def one(r):
            did,tid,db=r['did'],r['tid'],r['db']
            path=HERE/'ground_events'/f'{ds}-{did}-{tid}.json'
            if path.exists():
                return
            out={}
            for arm in ('plain','shared'):
                context=dict(schema=waves.ddl(ds,db),questions=r['questions'])
                if arm=='shared':
                    scopes={json.dumps(w['note'],sort_keys=True) for x in r['products'] for w in x['witnesses']}
                    context['previous_scope_fragments']=[json.loads(s) for s in sorted(scopes)]
                    context['current_field_fragments']=sorted({tuple(x['fields']) for x in r['products']})
                req,text=waves.request(client,ds,did,7,context,INSTRUCTION)
                s,reason=decode(text,r)
                out[arm]=dict(sql=s,reason=reason,key=req)
            write(path,dict(did=did,tid=tid,arms=out))
        with ThreadPoolExecutor(12) as pool:
            list(pool.map(one,plan))
    print(ds,'complete',len(plan),flush=True)


if __name__=='__main__':
    build(sys.argv[1])
    run(sys.argv[1])
