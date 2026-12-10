"""Transfer only the aggregate expression; retain the incumbent's row-source clauses."""
from repair import *
from experiment import schema
from probe import dbpath,quote
import sqlite3
from itertools import chain
@lru_cache(5000)
def view(ds,db,sql):
    sh=shape(ds,db,sql)
    if not sh:return
    n=sh[0]
    if any(n.args.get(c) for c in ('group','having','limit','offset','order','distinct')):return
    tables=[(t.alias_or_name,t.name.lower()) for t in n.find_all(exp.Table)]
    if len(set(t for a,t in tables))!=len(tables):return
    return n,tables
def operand(ds,db,x,tables):
    if not isinstance(x,exp.Column):return
    owners=[t for a,t in tables if (not x.table or x.table.lower()==a.lower()) and x.name.lower() in schema(ds,db).get(t,())]
    if len(owners)==1:return owners[0],x.name.lower()
CLASSES={'avg':exp.Avg,'sum':exp.Sum,'count':exp.Count}
def expression(ds,db,sql,op):
    v=view(ds,db,sql)
    if not v:return
    n,t=v
    if len(n.expressions)!=1:return
    x=n.expressions[0].unalias()
    if not isinstance(x,CLASSES[op]):return
    arg=x.this;distinct=isinstance(arg,exp.Distinct)
    if distinct:
        if len(arg.expressions)!=1:return
        arg=arg.expressions[0]
    if isinstance(arg,exp.Star):return ('','*',False)
    col=operand(ds,db,arg,t)
    if col:return (*col,distinct)
def proposal(ds,db,sql,op,m):
    v=view(ds,db,sql)
    if not v:return
    n,tables=v;table,col,distinct=m
    if col=='*':arg=exp.Star()
    else:
        a=next((a for a,t in tables if t==table),None)
        if a is None:return
        arg=exp.column(col,table=a,quoted=True)
    if distinct:arg=exp.Distinct(expressions=[arg])
    n=n.copy();n.set('expressions',[CLASSES[op](this=arg)])
    return n.sql(dialect='sqlite')
def op_for(q):
    if re.search(r'\b(each|per|most|least|highest|lowest|largest|smallest|grouped|maximum|minimum)\b',q,re.I):return
    hits=[a for a,pattern in [('avg',r'\b(average|mean)\b'),('sum',r'\b(sum of|combined total|total amount)\b'),('count',r'\b(how many|number of)\b')] if re.search(pattern,q,re.I)]
    return hits[0] if len(hits)==1 else None
@lru_cache(None)
def numeric(ds,db,t):
    with sqlite3.connect(dbpath(ds,db).resolve().as_uri()+'?mode=ro',uri=True) as c:
        return {r[1].lower() for r in c.execute('PRAGMA table_info('+quote(t)+')') if re.search('INT|REAL|NUM|DEC|DOUB|FLOAT',r[2],re.I)}
def evaluate(ds,split):
    _,refs,pool,meta=sources(ds,split);jobs=set();cases=[]
    arms=('question','peer','previous','joint','donor_sql')
    for i,(r,p,m) in enumerate(zip(refs,pool,meta)):
        if not r['tid']:continue
        q=m['q'].rsplit('|',1)[-1];db=r['db'];base=r['sql'];bs=signature(ds,db,base)
        op=op_for(q);v=view(ds,db,base)
        if not op or not v or bs is None:continue
        v0,tables=v
        if any(isinstance(x,(exp.AggFunc,exp.Window)) for y in v0.expressions for x in y.walk()) and len(v0.expressions)!=1:continue
        named={(t,col,False) for _,t in tables for col in numeric(ds,db,t) if re.search(r'\b'+re.escape(col.replace('_',' '))+r'\b',q,re.I)}
        lexical={('','*',False)} if op=='count' else named
        def single(s):return next(iter(s)) if len(s)==1 else None
        candidates=defaultdict(list)
        for j,s in enumerate(p['sqls']):
            key=expression(ds,db,s,op)
            if key and signature(ds,db,s) is not None and proposal(ds,db,base,op,key):candidates[key].append(j)
        qualified={key for key,slots in candidates.items() if len(slots)>=2 and any(signature(ds,db,p['sqls'][j])!=bs for j in slots)}
        # A unique measure in the previous display can corroborate a non-count operand.
        history=set()
        if op!='count' and re.search(r'\b(their|those|these|them|that|this|its)\b',q,re.I):
            old=pool[i-1]['sqls']
            for g in groups(ds,db,old)[:2]:
                prior=view(ds,db,old[g[0]])
                if prior:
                    n,ts=prior
                    cols=[operand(ds,db,x.unalias(),ts) for x in n.expressions]
                    nums={(t,c,False) for x in cols if x for t,c in [x] if c in numeric(ds,db,t) and not re.search(r'(?:^id$|_id$)',c)}
                    if len(nums)==1:history.update(nums)
        keys={'question':single(lexical),'peer':single(qualified),'previous':single(history),'joint':single(qualified&(lexical|history))}
        choice={}
        for arm,key in keys.items():
            if not key:continue
            s=proposal(ds,db,base,op,key)
            if s and signature(ds,db,s) not in (None,bs):choice[arm]=s
        if 'peer' in choice:choice['donor_sql']=p['sqls'][candidates[keys['peer']][0]]
        if choice:
            cases.append(dict(i=i,q=q,did=r['did'],tid=r['tid'],db=db,base=r['after']['ts'],incumbent=base,choice=choice))
            jobs.update((split,ds,db,s,m['gold']) for s in choice.values())
    path=H/f'measure_jobs_{split}_{ds}.json';write(path,sorted(jobs));subprocess.run([sys.executable,str(P/'labels.py'),str(path)],check=True)
    grades={tuple(k):v for k,v in read(path.with_suffix('.labels'))}
    out=[dict(did=r['did'],base=r['after']['ts'],**{a:r['after']['ts'] for a in arms}) for r in refs]
    for e in cases:
        e['ts']={a:grades[split,ds,e['db'],s,meta[e['i']]['gold']] for a,s in e['choice'].items()};out[e['i']].update(e['ts'])
    result={a:paired(out,'base',a) for a in arms}
    result['peer_vs_question']=paired(out,'question','peer')
    result['peer_vs_donor_sql']=paired(out,'donor_sql','peer')
    write(H/f'measure_{split}_{ds}.json',dict(n=len(out),scores=result,events=cases))
if __name__=='__main__':evaluate(*sys.argv[1:3])
