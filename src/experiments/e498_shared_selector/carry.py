"""Oracle reach and a two-parent extension using corroborated literal predicates."""
from evaluate import summarize
from build import *
from replay import choose
def lits(ds,db,s):
    a=parts(ds,db,s)
    return {f for f in a[1] if re.search(r"'[^']+'|\b\d+\b",f)} if a else set()
def run(ds,split):
    data=read(HERE/f'features_{split}_{ds}.json')
    _,base,pool,meta=sources(ds,split)
    seeds={e['i']:e['picks']['current_unstratified'] for e in read(next(X.glob('e496*/edit_'+split+'_'+ds+'.json')))['events'] if 'current_unstratified' in e['picks']}
    cnt=Counter();out=[];events=[]
    for i,r in enumerate(data):
        b=base[i];db=r['db'];ss=pool[i]['sqls'];q=meta[i]['q'];seed=seeds.get(i)
        inc=b['sql'] if seed is None else ss[seed];idx=seed
        if not r['tid']:prior=None;last=[];words=[]
        if r['tid']:
            k=choose(ds,db,q,inc,ss,prior,True,' '.join(words))
            if k is not None:idx=k
            ref=r['ref'];old=[lits(ds,db,s) for s in last];current=[lits(ds,db,s) for s in ss]
            # Oracle count: any correctly scored slot carries a literal in a prior top-two
            # representative that the original submission omitted and >=2 current slots retain.
            previous=set.union(set(),*old);missing=previous-lits(ds,db,b['sql'])
            if r['miss']:
                possible=set.union(set(),*(x for x,y in zip(current,r['flags']) if y))&missing
                if possible:cnt['parent_predicate']+=1
                possible={x for x in possible if sum(x in f for f in current)>=2}
                if possible:cnt['parent_predicate_two']+=1
                if possible and ref:cnt['parent_predicate_two_ref']+=1
            if k is None and ref and len(old)==2:
                common=old[0]&old[1]-lits(ds,db,inc)
                spoken=set(re.findall(r'\b\d+\b',' '.join(words)))
                common={f for f in common if set(re.findall(r'\b\d+\b',f))<=spoken}
                if common:
                    supports={j for j,f in enumerate(current) if common<=f}
                    gs=[c for c in r['g'] if set(c['slots'])&supports]
                    if len(gs)==1 and len(supports&set(gs[0]['slots']))>=2:
                        idx=min(supports&set(gs[0]['slots']));cnt['secondary_triggers']+=1
        score=r['base'] if idx is None else r['flags'][idx]
        orig=r['base'] if r['anchor'] is None else r['flags'][r['anchor']]
        out.append(dict(did=r['did'],db=db,tid=r['tid'],base=orig,extension=score))
        if orig!=score:events.append([r['did'],r['tid'],orig,score])
        prior=inc if idx is None else ss[idx];last=[ss[c['slots'][0]] for c in r['g'][:2]];words.append(q)
    (HERE/f'carry_{split}_{ds}.json').write_text(json.dumps(dict(counts=cnt,scores=summarize(out),events=events)))
if __name__=='__main__':run(*sys.argv[1:])
