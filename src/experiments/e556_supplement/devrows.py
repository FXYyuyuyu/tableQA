from pathlib import Path
import json,csv,sqlite3,collections,functools
H=Path(__file__).resolve().parent;E=H.parent;root=E.parents[1]
def read(p):return json.loads(p.read_text())
def data(ds):
    a=read(E/'e555_ablation'/f'paired_{ds}.json')
    b=read(E/'e548b_public_context/eval3'/f'paired_dev_{ds}.json')
    c=read(E/'e273_select_train'/f'cache_dev_e335ng_{ds[0]}.json')
    assert len(a)==len(b)==len(c)==dict(sparc=1203,cosql=1007)[ds]
    for i,(x,y,z) in enumerate(zip(a,b,c)):
        assert all(x[k]==y[k]==z[k] for k in ('did','tid','db'))
        for n,m in [('select6','six'),('press','witness')]:
            assert x['arms'][n]['sql']==y['sql'][m] and x['arms'][n]['final']==y['labels'][m]
        yield x,y,z
def path(ds,db):return root/'data'/ds/'database'/db/(db+'.sqlite')
def save(name,rows):
    with (H/(name+'.csv')).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
@functools.lru_cache(None)
def con(ds,db):return sqlite3.connect(path(ds,db).as_uri()+'?mode=ro',uri=True)
def error(ds,db,sql,gold,prev):
    from sqlglot import parse_one,exp
    try:
        c=con(ds,db).execute(sql)
        if not c.description:return 'execution',False
        c.fetchone()
    except sqlite3.Error:return 'execution',False
    def feat(s):
        a=parse_one(s,read='sqlite')
        norm=lambda x:x.sql(normalize=True,comments=False)
        tables=sorted(t.name.lower() for t in a.find_all(exp.Table))
        joins=sorted((j.side,j.kind,sorted(c.name.lower() for c in j.args['on'].find_all(exp.Column)) if j.args.get('on') else []) for j in a.find_all(exp.Join))
        where={norm(x) for x in a.find_all(exp.Where,exp.Having)}
        ops=sorted(norm(x) if not isinstance(x,exp.SetOperation) else x.key for x in a.find_all(exp.Group,exp.Distinct,exp.AggFunc,exp.SetOperation,exp.Order,exp.Limit,exp.Window))
        return (tables,joins),where,ops
    try:
        a,b=feat(sql),feat(gold)
        lost=bool(prev and (feat(prev)[1]&b[1])-a[1])
    except Exception:return 'unparsed',False
    for j,k in [(0,'source/join'),(2,'aggregation/order/set'),(1,'scope')]:
        if a[j]!=b[j]:return k,lost
    return 'projection/other',lost
if __name__=='__main__':
    from mtsql.common import bootstrap_paths
    bootstrap_paths()
    from eval.evaluation import Evaluator,get_sql,Schema,get_schema
    ev=Evaluator()
    rows=[];groups=[]
    for ds in ('sparc','cosql'):
        schema={};prev=''
        for x,y,z in data(ds):
            d,t,db,g=(z[k] for k in ('did','tid','db','gold'))
            if not t:prev=''
            if db not in schema:schema[db]=Schema(get_schema(str(path(ds,db))))
            hard=ev.eval_hardness(get_sql(schema[db],g))
            r=dict(ds=ds,did=d,turn=t+1,db=db,depth=min(t+1,4),hardness=hard,**{a:int(x['arms'][a]['final']['ts']) for a in ('base','select6','press')},cov6=int(any(y['coverage']['six'])),cov=int(any(y['coverage']['witness'])))
            s=y['sql']['witness']
            typ,lost=error(ds,db,s,g,prev) if not r['press'] else ('',False)
            r.update(error=typ,lost_prior_filter=int(lost),question=z['q'],submitted=s,gold=g)
            rows.append(r);prev=g
        panel=[r for r in rows if r['ds']==ds]
        print(ds,collections.Counter((r['cov'],r['press']) for r in panel),collections.Counter(r['error'] for r in panel),sum(r['lost_prior_filter'] for r in panel))
        for k,vs in [('depth',[1,2,3,4]),('hardness',['easy','medium','hard','extra'])]:
            assert set(vs)=={r[k] for r in panel}
            for v in vs:
                sample=[r for r in panel if r[k]==v];n=len(sample)
                hits=[sum(r[a] for r in sample) for a in ('base','select6','press')]
                print(ds,v,n,hits,*[round(i*100/n,2) for i in hits])
                groups.append(dict(ds=ds,by=k,group=v,N=n,**{a:round(i*100/n,2) for a,i in zip(('Base','Six','PRESS'),hits)},base_hits=hits[0],six_hits=hits[1],press_hits=hits[2]))
    save('strata',groups);save('turns',rows)
