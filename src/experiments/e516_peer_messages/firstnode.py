import pickle
from common516 import HERE,X,save,read
from messages import groups
def run(ds,cache):
    trainroute={r['i']:r for r in read(HERE/f'route_{ds}.json')['independent']}
    allr=read(HERE/f'replay_{ds}.json');rr={key:[r for r in allr if r['mode']==key] for key in ('independent','shared_all')}
    formal=read(next(X.glob(f'e429*/paired_{ds}.json')));ps=read(HERE/f'pools_{ds}.json');small=read(HERE/f'final4_{ds}.json')
    rows=[];details=[]
    for i,(f,r,kf) in enumerate(zip(formal,ps,small)):
        t=r['tid'];db=r['db']
        if t==0:gate=False
        b=rr['independent'][i];m=dict(did=r['did'],tid=t,base=b['base'],single=b['base'],base_cov=any(b['flags']),single_cov=any(b['flags']))
        if t==1 and i in trainroute:
            d=read(next(X.glob('e396_*'))/ds/(r['did']+'.json'));p=d['turns'][0]['arms']
            identical=all((a['pred_sql'],a['response'])==(z['pred_sql'],z['response']) for a,z in zip(p['independent']['chains'],p['shared_all']['chains']))
            act=p['shared_all']['winner'];k=trainroute[i]['k'];expected=trainroute[i]['d'];oldgroups=rr['independent'][i-1]['groups']
            gate=identical and act is not None and act!=k and any(act in g and expected in g for g in oldgroups)
            if gate:
                ss=r['independent'][:];ss[k]=r['shared_all'][k];ys=b['flags'][:];ys[k]=rr['shared_all'][i]['flags'][k]
                infos=[cache.get((s,db)) for s in ss];gs=groups([v['sig'] if v else None for v in infos])
                m.update(single=bool(gs and ys[gs[0][0]]),single_cov=any(ys))
                details.append(dict(i=i,did=r['did'],recipient=k,actual_donor=act,prev_receiver=rr['independent'][i-1]['flags'][k],prev_donor=rr['independent'][i-1]['flags'][act],before=b['flags'][k],after=ys[k],**{x:m[x] for x in ('base','single','base_cov','single_cov')}))
        m.update(ind7=f['arms']['independent']['final']['ts'],routed7=f['arms']['shared' if gate else 'independent']['final']['ts'],ind4=kf['ind4']['ts'],routed4=kf['share4' if gate else 'ind4']['ts'],gate=gate)
        rows.append(m)
    return dict(rows=rows,details=details)
if __name__=='__main__':
    cache={k[1]:v['value'] for k,v in pickle.load(open(next(X.glob('e396*/history/work_cache.pkl')),'rb')).items() if k[0]=='execute' and not v['error']}
    for ds in ('sparc','cosql'):save(HERE/f'firstnode_{ds}.json',run(ds,cache))
