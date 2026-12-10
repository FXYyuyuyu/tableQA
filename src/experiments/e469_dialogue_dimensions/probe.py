from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor,ProcessPoolExecutor
import sys
from engine import exp,select,execute,decode,choose
from run import H,E,g,call,prompter

def examples(ds):
    source=g.read(g.ROOT/'data'/ds/'train.json')
    meta={m['db_id']:m for m in g.read(g.ROOT/'data'/ds/'tables.json')}
    skip={'game_1','gymnast','music_2','program_share','loan_1'}
    for other in ('sparc','cosql'):
        skip.update(r['db'] for r in g.read(H/f'panel_{other}.json'))
    examples=[]
    for i in sorted(range(len(source)),key=lambda n:g.digest(['e469probe',ds,n])):
        d=source[i];db=d['database_id']
        if db in skip or not d['interaction']:continue
        a=d['interaction'][0];tree=select(a['query'])
        if not isinstance(tree,exp.Select) or len(tree.expressions)!=1 or not isinstance(tree.expressions[0],exp.Column):continue
        if not tree.args.get('from_') or not isinstance(tree.args['from_'].this,exp.Table) or not tree.args.get('where'):continue
        if tree.find(exp.Subquery) or any(tree.args.get(k) for k in ('joins','distinct','group','order','having','limit','with_')):continue
        table=tree.args['from_'].this;old=tree.expressions[0].name
        tables=[x.lower() for x in meta[db]['table_names_original']]
        if table.name.lower() not in tables:continue
        tid=tables.index(table.name.lower())
        fields=[c for j,c in meta[db]['column_names_original'] if j==tid]
        if old.lower() not in {f.lower() for f in fields}:continue
        dbfile=g.ROOT/'data'/ds/'database'/db/(db+'.sqlite')
        for new in sorted((f for f in fields if f.lower()!=old.lower()),key=lambda c:g.digest([i,c])):
            cases=[]
            for pop in ('same','all'):
                for view in ('add','replace'):
                    t=tree.copy();c=exp.column(new,quoted=True)
                    t.set('expressions',([tree.expressions[0].copy(),c] if view=='add' else [c]))
                    if pop=='all':t.set('where',None)
                    q=('For the same records as before, ' if pop=='same' else 'Across the entire '+table.name.replace('_',' ')+' table this time, ')
                    q+=('show the earlier column and also the '+new.replace('_',' ')+'.' if view=='add' else 'show only the '+new.replace('_',' ')+'.')
                    cases.append(dict(q=q,pop=pop,view=view,gold=t.sql(dialect='sqlite')))
            signatures=[execute(dbfile,c['gold']) for c in cases]
            if all(s and s[1] for s in signatures) and len(set(signatures))==4:
                examples.append(dict(did=i,db=db,first=a['query'],q0=a['utterance'],cases=cases));skip.add(db);break
        if len(examples)==16:break
    return examples

def run_probe(ds,d,ddl):
    path=g.ROOT/'data'/ds/'database'/d['db']/(d['db']+'.sqlite')
    for n,c in enumerate(d['cases']):
        c['arms']={}
        for a in ('full','flat'):
            options=[]
            for k in range(2):
                key,ans=call(a,k,ddl,[d['q0'],c['q']],d['first'],d['first'],d['did'])
                _,vals,_=decode(ans,a=='flat',path)
                options.extend((2*k+s,q) for s,q in vals)
            c['arms'][a]=dict(candidates=options,selected=choose(options,path,(d['did']+1)%4))
    return d
if __name__=='__main__':
    for ds in ('sparc','cosql'):
        out=examples(ds);p=prompter(ds)
        ddl={d['db']:p._pm.get_db_prompt(p._args,d['db']) for d in out}
        with ThreadPoolExecutor(20) as pool:done=list(pool.map(lambda d:run_probe(ds,d,ddl[d['db']]),out))
        g.write(H/f'probe_{ds}.json',done)
