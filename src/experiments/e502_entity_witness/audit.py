"""Count all projection disagreements and verify existing submissions with entity witnesses."""
import hashlib
import json
import re
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(next(HERE.parent.glob('e501_*'))))
from run import BASE, base_slots, exp, grounded_request, parse, read, sources, sqlglot
from build import components, dbpath
from evaluate import summarize
from extended479 import entity_query, rows as key_rows, primary_key
from extended479 import sources as flat_tables

comp = lru_cache(4096)(components)
UNIQUE = re.compile(r'\b(distinct|unique|without (?:any )?duplicates|no duplicates)\b',re.I)
REF = re.compile(r'\b(their|its|his|her|these|those|among them)\b',re.I)
ARMS = ('word','entity','history')

def contrast(ds,db,b,s):
    a,c = comp(ds,db,b),comp(ds,db,s)
    return bool(a and c and a[0]!=c[0] and a[1:]==c[1:])


@lru_cache(512)
def profile(ds,db,s):
    fields = parse(ds,db,s)
    if not fields:
        return
    n=sqlglot.parse_one(s,read='sqlite')
    if any(n.args.get(k) for k in ('group','having','limit','offset','qualify')):
        return
    tables=flat_tables(n)
    if not tables:
        return
    keys=[]; indices={}
    for t in sorted(tables,key=lambda x:x.name.lower()):
        pk=primary_key(ds,db,t.name)
        if not pk:
            return
        indices[t.name.lower()]=(len(keys),len(pk))
        keys.extend(exp.column(c,table=t.alias_or_name,quoted=True) for c in pk)
    # Read lineage for diagnostics. The probe is never a submission.
    distinct=bool(n.args.get('distinct'))
    n.set('distinct',None)
    n.set('order',None)
    n.set('expressions',keys+[e.unalias() for e in n.expressions])
    con=sqlite3.connect(dbpath(ds,db).resolve().as_uri()+'?mode=ro',uri=True)
    end=time.monotonic()+1
    con.set_progress_handler(lambda: int(time.monotonic()>end),10000)
    try:
        values=con.execute(n.sql(dialect='sqlite')).fetchmany(4001)
    except sqlite3.Error:
        return
    finally:
        con.close()
    if not values or len(values)>4000:
        return
    mapped={}
    for v in values:
        key=v[:len(keys)]
        if None in key or key in mapped:
            return
        mapped[key]=v[len(keys):]
    return fields[1],distinct,indices,mapped


def examples(first,second):
    if not first or not second or first[2]!=second[2] or first[3].keys()!=second[3].keys():
        return
    fa,da,_,a=first
    fb,db,_,b=second
    by_value=defaultdict(list)
    for k,v in a.items():
        by_value[v].append(k)
    if fa==fb and da!=db:
        keys=next((sorted(ks,key=repr)[:2] for _,ks in sorted(by_value.items(),key=lambda x:repr(x[0])) if len(ks)>1),[])
        if keys:
            return 'duplicate',keys
    if fa!=fb:
        for k in sorted(a,key=repr):
            if a[k]!=b[k]:
                return 'fields',[k]


def linked(ds,db,parents,indices,keys):
    if not parents:
        return False
    shared=set(indices)
    for s in parents:
        if not s or not parse(ds,db,s):
            return False
        ident=entity_query(ds,db,s)
        if not ident or ident[0] not in shared:
            return False
        table,_,query=ident
        start,width=indices[table]
        previous=key_rows(ds,db,query)
        if not previous or not all(tuple((type(v).__name__,repr(v)) for v in k[start:start+width]) in previous for k in keys):
            return False
        shared={table}
    return True


def decision(q,curr,alt,columns):
    if curr[0]==alt[0] and curr[1]!=alt[1] and UNIQUE.search(q):
        # The explicit DISTINCT refers to these projected attributes.
        cleaned=UNIQUE.sub('',q)
        if target_fields(cleaned,columns)==alt[0] and alt[1]:
            return True
    target=target_fields(q,columns)
    return bool(target and alt[0]==target and curr[0]!=target)


def target_fields(q,columns):
    direct=grounded_request(q,columns)
    if direct:
        return direct
    m=re.fullmatch(r'\s*(?:please )?(?:show|give|list|display)(?: me)? (?:only |just )?(?:the )?([a-z ,]+?)[?.! ]*',q,re.I)
    if m:
        return grounded_request('their '+m[1],columns)


def safe(value):
    return json.loads(json.dumps(value,default=str))


def assess(ds,split):
    features=read(BASE/f'features_{split}_{ds}.json')
    _,baseline,pool,meta=sources(ds,split)
    assert len(features)==len(baseline)==len(pool)==len(meta)
    counts=defaultdict(Counter); cases=[]; scores=[]
    for i,(r,b,p,m,slot) in enumerate(zip(features,baseline,pool,meta,base_slots(ds,split,features))):
        assert all((str(v['did']),v['tid'])==(str(r['did']),r['tid']) for v in (b,p,m))
        sqls=p['sqls']; db=r['db']; q=m['q'].rsplit('|',1)[-1]
        inc=sqls[slot] if slot is not None else b['sql']
        y=bool(r['flags'][slot] if slot is not None else r['base'])
        score=dict(did=r['did'],tid=r['tid'],db=db,base=y,**dict.fromkeys(ARMS,y))
        scores.append(score)
        if not r['tid']:
            continue
        assert r['did']==features[i-1]['did'] and r['tid']==features[i-1]['tid']+1
        for name,base,correct in [('original',b['sql'],r['base']),('combined',inc,y)]:
            peers=[k for k,s in enumerate(sqls) if s!=base and contrast(ds,db,base,s)]
            label='right' if correct else 'wrong'
            c=counts[name]
            c[label]+=1
            c[label+'_disagreement']+=bool(peers)
            c[label+'_opposite']+=any(bool(r['flags'][k])!=correct for k in peers)
        if not peers:
            continue
        parents=[pool[i-1]['sqls'][g['slots'][0]] for g in features[i-1]['g'][:2]]
        pa=profile(ds,db,inc)
        # The lexical comparator also runs when no database witness can be recovered.
        parsed={s:parse(ds,db,s) for s in {inc,*(sqls[k] for k in peers)}}
        cols={f for v in parsed.values() if v for f in v[1]}
        options=defaultdict(list); witnesses=[]; seen=set()
        for k in peers:
            alt=sqls[k]
            if alt in seen:continue
            seen.add(alt)
            def descriptor(s):
                return (parsed[s][1],bool(sqlglot.parse_one(s,read='sqlite').args.get('distinct')))
            favored=parsed[inc] and parsed[alt] and decision(q,descriptor(inc),descriptor(alt),cols)
            if favored:options['word'].append(k)
            pb=profile(ds,db,alt); w=examples(pa,pb)
            if not w:continue
            kind,keys=w
            history=bool(REF.search(q) and linked(ds,db,parents,pa[2],keys))
            witness=dict(k=k,kind=kind,keys=keys,tables=pa[2],displays=[
                dict(columns=p0[0],distinct=p0[1],values=[p0[3][key] for key in keys]) for p0 in (pa,pb)],
                in_previous=history)
            witnesses.append(safe(witness))
            if favored:
                options['entity'].append(k)
                if history:options['history'].append(k)
        for arm in ARMS:
            if len({sqls[k] for k in options[arm]})==1:
                score[arm]=bool(r['flags'][options[arm][0]])
                counts['switch'][arm]+=1
        for cut,ws in [('entity',witnesses),('history',[w for w in witnesses if w['in_previous']])]:
            counts[cut][label]+=bool(ws)
            counts[cut][label+'_opposite']+=any(bool(r['flags'][w['k']])!=y for w in ws)
        cases.append(dict(i=i,db=db,did=r['did'],tid=r['tid'],question=q,incumbent=inc,slots=peers,witnesses=witnesses,options=options,scores=score))
    if split=='dev':
        assert counts['original']['wrong_opposite']==dict(sparc=20,cosql=17)[ds]
    out=dict(counts=counts,paired=summarize(scores),cases=cases)
    (HERE/f'audit_{split}_{ds}.json').write_text(json.dumps(out,default=str,ensure_ascii=False))
    print(ds,split,dict(counts),out['paired'],flush=True)

if __name__=='__main__':
    assess(*sys.argv[1:])
