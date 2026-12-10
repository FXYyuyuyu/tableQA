from online import H,X,ARMS,generate,groups,sys,read,write
sys.path.insert(0,str(next(X.glob('e492_*'))))
from dev492 import ev,copy,os,shutil,original_record
def tables(rows,formal,ds,S,r4):
    from uncast import uncast
    panel=[];prior=[]
    for i,r in enumerate(formal):
        if not r['tid']:qs=[];prior=[]
        qs.append(r['q'])
        sql=[c['sql'] for c in r['cands']]
        gs=groups(ds,r['db'],sql)
        if len(prior)>=2 and len(gs)>=2 and len(gs[0])-len(gs[1])<=1:
            panel.append(dict(i=i,did=r['did'],tid=r['tid'],db=r['db'],q=qs.copy(),prior=prior))
        prior=[dict(sql=sql[g[0]],votes=len(g)) for g in gs[:2]]
    result=dict(typed_select=(rows,formal))
    generate(ds,panel,len(panel),'panel_dev_'+ds)
    for arm in ARMS:
        proxy,core=copy.deepcopy((rows,formal))
        for r in panel:
            i,db=r['i'],r['db'];raw=read(H/'requests'/ds/(r['requests'][arm]+'.json'))['sql']
            _,(s,hit)=S._prep_one((raw,db));rep=S.rep(raw,db)
            proxy[i]['cands'].append(dict(slot=7,sql=s,r4=hit,raw=raw))
            core[i]['cands'].append(dict(slot=7,sql=uncast(r4.get((rep,db),rep)),raw=rep,r4=(rep,db) in r4))
        result[arm]=(proxy,core)
    return result
def record(report,data,work):
    for ds,d in data.items():write(H/'dev'/f'final_{ds}.json',d['final'])
    original_record(report,data,work)
if __name__=='__main__':
    ev.OUTPUT=H/'dev';ev.OUTPUT.mkdir(exist_ok=True);ev.ARMS=list(ARMS)
    os.environ.update(EXPERIMENT_OUT=str(ev.OUTPUT),EXPERIMENT_MODES=','.join(['baseline','typed_select',*ARMS]))
    if not (ev.OUTPUT/'work_cache.pkl').exists():shutil.copy2(next(X.glob('e492*/extra/work_cache.pkl')),ev.OUTPUT/'work_cache.pkl')
    ev.record_results=record;ev.build_tables=tables
    ev.run()
