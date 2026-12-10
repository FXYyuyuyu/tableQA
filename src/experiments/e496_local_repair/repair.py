"""Counterfactual component transfer into the frozen submitted SQL."""
from pathlib import Path
import sys,json,re,subprocess
from collections import defaultdict,Counter
from functools import lru_cache
H=Path(__file__).resolve().parent;X=H.parent
P=next(X.glob('e495_*'));sys.path.insert(0,str(P))
from novelty import shape,signature,material,bridges,donor_filters,read,write,exp,paired
from probe import facts, groups
MODES=('question','current_donor','previous_selected','previous_pair','combined','witnessed','protected')
DEPEND=re.compile(r'\b(these|those|them|their|its|among|of the above|same|which ones)\b',re.I)
RESET=re.compile(r'\b(instead|other than|except|without|all other|not|or)\b',re.I)
@lru_cache(12000)
def patch(ds,db,sql,f,previous_facts):
    sh=shape(ds,db,sql)
    if not sh:return
    n,_,clauses,bindings=sh
    if f in bindings:return
    t,c,v=f;tables=list(n.find_all(exp.Table))
    alias=[x.alias_or_name for x in tables if x.name.lower()==t]
    if len(alias)==1:
        condition=exp.EQ(this=exp.column(c,table=alias[0],quoted=True),expression=exp.Literal.string(v))
        route='local'
    elif not alias:
        # Derive a unique foreign-key restriction directly on the receiver's schema.
        keys=[(tab.alias_or_name,col,val) for owner,col,val in bridges(ds,db,f) for tab in tables if tab.name.lower()==owner]
        if len(keys)!=1:return
        a,col,val=keys[0]
        condition=exp.EQ(this=exp.column(col,table=a,quoted=True),expression=exp.convert(val))
        route='fk'
    else:return
    conflicts=[(k,j) for k,j in bindings.items() if k[:2]==f[:2] and k!=f]
    mutant=n.copy()
    if conflicts:
        if len(conflicts)!=1 or conflicts[0][0] not in previous_facts:return
        remaining=[x.copy() for j,x in enumerate(clauses) if j!=conflicts[0][1]]
        mutant.set('where',exp.Where(this=exp.and_(*remaining)) if remaining else None)
        route+='_replace'
    child=mutant.where(condition).sql(dialect='sqlite')
    before=signature(ds,db,sql);after=signature(ds,db,child)
    if not before or not after or not after[1] or after==before:return
    return child,route
def sources(ds,split):
    cases=read(P/f'{split}_{ds}.json')['events']
    info={x['i']:x for x in cases}
    base=read(next(X.glob('e422*/paired_'+split+'_'+ds+'.json')))
    sqls=read(next(X.glob('e448*/calibration_'+ds+'.json'))) if split=='train' else read(P/f'dev_sql_{ds}.json')
    meta=read(next(X.glob('e383*/pool_'+ds+'_scoped_values.json'))) if split=='train' else read(next(X.glob('e273*/cache_dev_e335ng_'+ds[0]+'.json')))
    return info,base,sqls,meta
def run(ds,split):
    info,base,sqls,meta=sources(ds,split);cases=[];jobs=set()
    for i,(r,p,m) in enumerate(zip(base,sqls,meta)):
        if not r['tid']:continue
        assert (r['did'],r['tid'],r['db'])==(str(m['did']),m['tid'],m['db'])
        db=r['db'];q=m['q'].rsplit('|',1)[-1];pred=r['sql'];bs=signature(ds,db,pred)
        current=info.get(i,{}).get('cards',[])
        prev=info.get(i-1,{}).get('cards',[])
        prior=base[i-1]['sql'];previous=sqls[i-1]['sqls']
        supported={tuple(c['f']) for c in prev if any(material(ds,db,previous[k],tuple(c['f'])) for k in c['voters'])}
        if base[i-1]['tid']==0:
            literals=facts(ds,db,meta[i-1]['q'].rsplit('|',1)[-1],set())
            supported={f for fs in literals.values() for f in fs if any(material(ds,db,s,f) for s in previous)}
        parents=groups(ds,db,previous)[:2] if supported else []
        old=tuple(sorted(supported))
        choices=defaultdict(list)
        def add(arm,f,source):
            child=patch(ds,db,pred,f,old if source=='current' else ())
            if child:choices[arm].append((child[0],child[1],f,source))
        for c in current:
            f=tuple(c['f'])
            witnessed=any(signature(ds,db,p['sqls'][k])!=bs and material(ds,db,p['sqls'][k],f) for k in c['voters'])
            if c['unique']:add('question',f,'current')
            if witnessed:
                for a in ('current_donor','combined','witnessed'):add(a,f,'current')
        if DEPEND.search(q) and not RESET.search(q):
            for f in supported:
                if any(tuple(c['f'])[:2]==f[:2] and tuple(c['f'])!=f for c in current):continue
                in_anchor=f in donor_filters(ds,db,prior)
                if in_anchor:add('previous_selected',f,'previous')
                if not any(material(ds,db,previous[g[0]],f) for g in parents):continue
                for a in ('previous_pair','combined'):add(a,f,'previous')
                if any(signature(ds,db,s)!=bs and material(ds,db,s,f) for s in p['sqls']):add('witnessed',f,'previous')
        # Only a literal's absence throughout WHERE permits a new positive conjunct.
        # Retain the entire incumbent when an OR/IN, negation, or multi-entity scope is active.
        sh=shape(ds,db,pred)
        where=sh[0].args.get('where') if sh else None
        complex_scope=where and any(isinstance(x,(exp.Or,exp.In,exp.Not)) for x in where.walk())
        plural_scope=re.search(r'\b(both|too|as well|these two|those two)\b',q,re.I)
        if not complex_scope and not plural_scope:
            choices['protected']=list(choices['witnessed'])
        picks={}
        for a,cs in choices.items():
            if len({signature(ds,db,x[0]) for x in cs})==1:picks[a]=cs[0]
        if picks:
            cases.append(dict(i=i,did=r['did'],tid=r['tid'],db=db,q=q,before=pred,base=r['after']['ts'],picks=picks))
            jobs.update((split,ds,db,x[0],m['gold']) for x in picks.values())
    jobfile=H/f'jobs_{split}_{ds}.json';write(jobfile,sorted(jobs))
    subprocess.run([sys.executable,str(P/'labels.py'),str(jobfile)],check=True)
    grades={tuple(k):v for k,v in read(jobfile.with_suffix('.labels'))}
    rows=[dict(did=r['did'],base=r['after']['ts'],**{a:r['after']['ts'] for a in MODES}) for r in base]
    for c in cases:
        scores={}
        for a,x in c['picks'].items():
            scores[a]=grades[split,ds,c['db'],x[0],meta[c['i']]['gold']]
        c['ts']=scores;rows[c['i']].update(scores)
    scores={a:paired(rows,'base',a) for a in MODES}
    scores['donor_vs_question']=paired(rows,'question','current_donor')
    scores['multi_vs_single_history']=paired(rows,'previous_selected','previous_pair')
    write(H/f'repair_{split}_{ds}.json',dict(n=len(rows),scores=scores,events=cases))
if __name__=='__main__':run(*sys.argv[1:3])
