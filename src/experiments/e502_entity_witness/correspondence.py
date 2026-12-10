"""Check whether two previous entities become indistinguishable in the shorter output."""
import re
import sys
from collections import Counter, defaultdict

from audit import (BASE,HERE,base_slots,comp,dbpath,exp,json,parse,profile,read,sources,sqlglot,summarize)
from build import perturbed,signature
from experiment import named

CUE=re.compile(r'\b(for each|each of|corresponding|along with|together with|as well as|also)\b',re.I)


def parent_maps(ds,db,parents,extra):
    maps=[]
    for sql in parents:
        p=profile(ds,db,sql)
        if not p or not set(extra)<=set(p[0]):
            return
        ix=[p[0].index(f) for f in extra]
        owner=extra[0].split('.')[0]
        if any(f.split('.')[0]!=owner for f in extra):
            return
        off,n=p[2][owner]
        mapping={}
        for joined,vals in p[3].items():
            key=joined[off:off+n]; value=tuple(vals[j] for j in ix)
            if key in mapping and mapping[key]!=value:
                return
            mapping[key]=value
        maps.append(mapping)
    return maps


def pair_for(ds,db,left,right,parents,q):
    if not left or not right or left[2]!=right[2] or left[3].keys()!=right[3].keys():
        return
    lf,rf=left[0],right[0]
    if not set(lf)<set(rf) or not all(named(f,q) for f in lf) or len(lf)!=len(set(lf)) or len(rf)!=len(set(rf)):
        return
    extra=[f for f in rf if f not in lf]
    if not parents or not all((p:=parse(ds,db,s)) and set(extra)<=set(p[1]) for s in parents):
        return
    maps=parent_maps(ds,db,parents,extra)
    if not maps:
        return ('component',None)
    owner=extra[0].split('.')[0]; off,n=right[2][owner]
    seen={}
    for joined in sorted(right[3],key=repr):
        ident=joined[off:off+n]
        target=left[3][joined]
        label=tuple(right[3][joined][rf.index(f)] for f in extra)
        if None in label or None in target or not all(m.get(ident)==label for m in maps):
            continue
        if target in seen:
            oldkey,oldlabel=seen[target]
            if oldkey!=ident and oldlabel!=label:
                return ('collision',dict(table=owner,keys=[oldkey,ident],labels=[oldlabel,label],display=target))
        else:
            seen[target]=(ident,label)
    return ('component',None)


def equivalent(ds,db,options,sqls):
    if not options:
        return
    if len(options)==1:
        return options[0]
    observations=[(comp(ds,db,sqls[k])[0],signature(ds,db,sqls[k]),perturbed(ds,db,sqls[k])) for k in options]
    if observations[0][1] is not None and observations[0][2] is not None and all(o==observations[0] for o in observations):
        return min(options)


def census(ds,split):
    audit=read(HERE/f'audit_{split}_{ds}.json')
    cases={e['i']:e for e in audit['cases']}
    records=read(BASE/f'features_{split}_{ds}.json')
    _,base,pool,_=sources(ds,split)
    names=('word_equiv','entity_equiv','history_equiv','parent_display','parent_collision')
    out=[];events=[];stats=Counter();subtypes=defaultdict(Counter)
    for i,(r,k) in enumerate(zip(records,base_slots(ds,split,records))):
        y=bool(r['base'] if k is None else r['flags'][k])
        row=dict(did=r['did'],db=r['db'],tid=r['tid'],base=y,**dict.fromkeys(names,y))
        out.append(row)
        if i not in cases:continue
        e=cases[i];db=r['db'];sqls=pool[i]['sqls'];inc=e['incumbent'];q=e['question']
        parents=[pool[i-1]['sqls'][g['slots'][0]] for g in records[i-1]['g'][:2]]
        options={a+'_equiv':ks for a,ks in e['options'].items()}
        sample={}
        types=set()
        for slot in e['slots']:
            alt=sqls[slot]
            if y!=bool(r['flags'][slot]):
                # Components can overlap: e.g. an aggregate can also add a column.
                a,b=[sqlglot.parse_one(s,read='sqlite') for s in (inc,alt)]
                if a.find(exp.AggFunc) or b.find(exp.AggFunc):types.add('aggregate_present')
                if a.find(exp.Star) or b.find(exp.Star):types.add('star_present')
                if bool(a.args.get('distinct'))!=bool(b.args.get('distinct')):types.add('distinct_changed')
                if len(a.expressions)!=len(b.expressions):types.add('arity_changed')
                if parse(ds,db,inc) and parse(ds,db,alt):types.add('both_plain_fields')
            if not CUE.search(q):continue
            pair=pair_for(ds,db,profile(ds,db,inc),profile(ds,db,alt),parents,q)
            if pair:
                options.setdefault('parent_display',[]).append(slot)
                if pair[0]=='collision':
                    options.setdefault('parent_collision',[]).append(slot)
                    sample[slot]=pair[1]
        subtypes['right' if y else 'wrong'].update(types)
        picks={}
        for arm in names:
            choice=equivalent(ds,db,options.get(arm,[]),sqls)
            if choice is not None:
                row[arm]=bool(r['flags'][choice]);stats[arm]+=1;picks[arm]=choice
        if picks:
            events.append(dict(i=i,db=db,did=r['did'],tid=r['tid'],question=q,choices=picks,example=sample,scores=row))
    result=dict(switches=stats,paired=summarize(out),events=events,subtypes=subtypes)
    (HERE/f'correspondence_{split}_{ds}.json').write_text(json.dumps(result,default=str,indent=1))
    print(ds,split,stats,result['paired'],flush=True)


if __name__=='__main__':
    census(*sys.argv[1:])
