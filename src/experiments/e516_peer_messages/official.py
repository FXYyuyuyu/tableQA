import os,pickle,sys
from common516 import HERE,X,read,save,subset
sys.argv=[sys.argv[0],'history']
sys.path.insert(0,str(next(X.glob('e396_*'))))
import evaluate as dev
basebuild=dev.build_tables
modes=['ind4','share4']
def historical(ds,rows):
    data={a:[] for a in ('independent','shared_all','q4b')}
    prev=None
    for r in rows:
        did,t,db=r['did'],r['tid'],r['db']
        if did!=prev:
            trace=read(dev.HERE/ds/(did+'.json'))
            q4=[read(next(X.glob('e473_*'))/'q4b'/ds/f'{did}-{k}.json') for k in range(7)]
            prev=did
        for a,z in data.items():
            chains=[tr[t] for tr in q4] if a=='q4b' else trace['turns'][t]['arms'][a]['chains']
            assert all(tr['db_id']==db and tr['turn_id']==t for tr in chains)
            z.append([tr['pred_sql'] or '' for tr in chains])
    return data
def make(rows,formal,ds,S,r4):
    full=basebuild(rows,formal,ds,S,r4);chosen,stats=subset(ds)
    save(HERE/f'subset_{ds}.json',stats)
    save(HERE/f'pools_{ds}.json',[dict(did=r['did'],tid=r['tid'],db=r['db'],q=r['q'],gold=r['gold'],**{a:[c['sql'] for c in full[a][1][i]['cands']] for a in ('independent','shared_all','q4b')}) for i,r in enumerate(rows)])
    result={'typed_select':full['typed_select']}
    for a,name in zip(('independent','shared_all'),modes):
        result[name]=tuple([dict(r,cands=[c for c in r['cands'] if c['slot'] in chosen]) for r in view] for view in full[a])
    return result
if __name__=='__main__':
    dev.build_tables=make;dev.frozen_inputs=historical;dev.ARMS=modes;dev.OUTPUT=HERE/'evaluation';dev.OUTPUT.mkdir(exist_ok=True)
    os.environ.update(EXPERIMENT_OUT=str(dev.OUTPUT),EXPERIMENT_MODES=','.join(['baseline','typed_select',*modes]))
    path=dev.OUTPUT/'work_cache.pkl'
    if not path.exists():
        caches={}
        for source in [next(X.glob('e424*/evaluation/work_cache.pkl')),dev.HERE/'history/work_cache.pkl']:
            caches.update(pickle.load(open(source,'rb')))
        path.write_bytes(pickle.dumps(caches))
    dev.run()
