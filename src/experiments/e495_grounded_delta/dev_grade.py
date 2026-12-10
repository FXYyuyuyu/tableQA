import sys,os,copy,shutil,json
from pathlib import Path
H=Path(__file__).resolve().parent;X=H.parent
sys.path.insert(0,str(next(X.glob('e492_*'))))
from dev492 import ev,original_record
def read(p):return json.loads(p.read_text())
def tables(rows,formal,ds,S,r4):
    from uncast import uncast
    panel=read(H/f'panel_dev_{ds}_native.json')['rows']
    out={'typed_select':(rows,formal)}
    for arm in ev.ARMS:
        a,b=copy.deepcopy((rows,formal))
        for r in panel:
            i=r['i'];db=r['db'];assert (rows[i]['did'],rows[i]['tid'])==(r['did'],r['tid'])
            raw=read(H/'requests'/ds/(r['requests'][arm]+'.json'))['sql']
            _,(s,hit)=S._prep_one((raw,db));rep=S.rep(raw,db)
            a[i]['cands'][6]=dict(slot=6,raw=raw,sql=s,r4=hit)
            b[i]['cands'][6]=dict(slot=6,raw=rep,sql=uncast(r4.get((rep,db),rep)),r4=(rep,db) in r4)
        (H/'dev'/f'slot_{ds}_{arm}.json').write_text(json.dumps({r['i']:b[r['i']]['cands'][6]['sql'] for r in panel}))
        out[arm]=(a,b)
    return out
def record(report,data,work):
    for ds,d in data.items():(H/'dev'/f'final_{ds}.json').write_text(json.dumps(d['final']))
    original_record(report,data,work)
if __name__=='__main__':
    ev.OUTPUT=H/'dev';ev.OUTPUT.mkdir(exist_ok=True);ev.ARMS=['blind','first','both']
    os.environ.update(EXPERIMENT_OUT=str(ev.OUTPUT),EXPERIMENT_MODES='baseline,typed_select,blind,first,both')
    if not (ev.OUTPUT/'work_cache.pkl').exists():shutil.copy2(next(X.glob('e494*/dev/work_cache.pkl')),ev.OUTPUT/'work_cache.pkl')
    ev.build_tables=tables;ev.record_results=record;ev.run()
