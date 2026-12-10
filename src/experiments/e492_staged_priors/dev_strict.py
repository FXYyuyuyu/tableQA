import shutil
from dev492 import ev,H,copy,os,execute,original_record
from priors import write
def tables(rows,formal,ds,S,r4):
    proxy,core=copy.deepcopy((rows,formal));ledger={};calls=0;stops=0
    for a,b in zip(proxy,core):
        slots=[1,2,4,5,6];did,t,db=a['did'],a['tid'],a['db']
        sqls={a['cands'][k]['sql'] for k in slots}
        if len(sqls)==1 and execute(ds,db,next(iter(sqls)))[0]=='ok':
            stops+=1
            for r in (a,b):r['cands']=[r['cands'][k] for k in slots]
        else:slots=range(7)
        for k in slots:
            calls+=t-ledger.get((did,k),-1);ledger[did,k]=t
    write(H/f'strict_dev_cost_{ds}.json',dict(stops=stops,charged=calls))
    return dict(typed_select=(rows,formal),strict=(proxy,core))
if __name__=='__main__':
    ev.OUTPUT=H/'strict_dev';ev.OUTPUT.mkdir(exist_ok=True);ev.ARMS=['strict']
    if not (ev.OUTPUT/'work_cache.pkl').exists():shutil.copy2(H/'extra/work_cache.pkl',ev.OUTPUT/'work_cache.pkl')
    os.environ.update(EXPERIMENT_OUT=str(ev.OUTPUT),EXPERIMENT_MODES='baseline,typed_select,strict')
    ev.build_tables=tables
    def record(report,data,work):
        for ds,d in data.items():write(ev.OUTPUT/f'final_{ds}.json',d['final'])
        original_record(report,data,work)
    ev.record_results=record
    ev.run()
