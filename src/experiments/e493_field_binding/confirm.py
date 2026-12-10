"""Sequential public output-field sharing and an otherwise identical no-history control."""
from experiment import *
from history import CUE
import os
def dev_rows(ds):
    script=next(X.glob('e345*/run.py'))
    os.environ['EXPERIMENT_OUT']=str(H)
    ns={'__file__':str(script),'__name__':'definitions_only'}
    exec(compile(script.read_text(),str(script),'exec'),ns)
    import sel
    raw=read(next(X.glob('e273*/cache_dev_e335ng_'+ds[0]+'.json')))
    for r in raw:r['cands']=r['cands'][:7]
    formal=ns['formal_candidates'](ds,raw,sel)
    grades=read(next(X.glob('e492*/dev/paired_'+ds+'.json')))
    canon=read(next(X.glob('e422*/paired_dev_'+ds+'.json')))
    assert len(grades)==len(formal)==len(canon)
    for r,g,c in zip(formal,grades,canon):
        assert all((r['did'],r['tid'],r['db'])==(x['did'],x['tid'],x['db']) for x in (g,c))
        yield dict(r,selected=c['sql'],base=c['after']['ts'],correct=g['arms']['typed_select']['slots'],sqls=[k['sql'] for k in r['cands']]),None
def confirm(ds,rows,split):
    modes=('history','no_history')
    output=[];events=[]
    for r,_ in rows:
        db=r['db'];base=r['selected'];bs=parse(ds,db,base)
        if not r['tid']:prev={}
        picks={}
        if r['tid'] and bs and CUE.search(r['q'].rsplit('|',1)[-1]):
            old=set(bs[1]);qs=r['sqls'];g=groups(ds,db,qs)
            sig=signature(ds,db,base)
            idx=next((j for j,slots in enumerate(g[:2]) if signature(ds,db,qs[slots[0]])==sig),None)
            if idx is not None and len(g)>=2:
                for k in g[1-idx]:
                    v=parse(ds,db,qs[k])
                    if not v or v[0]!=bs[0] or not old<set(v[1]):continue
                    extra=set(v[1])-old
                    if {f.split('.')[0] for f in old}&{f.split('.')[0] for f in extra}:continue
                    picks.setdefault('no_history',k)
                    if prev.get('history') and extra<=set(prev['history'][1]):picks.setdefault('history',k)
        labels={};before=prev
        prev={}
        for m in modes:
            k=picks.get(m);s=base if k is None else r['sqls'][k]
            labels[m]=r['base'] if k is None else bool(r['correct'][k])
            prev[m]=parse(ds,db,s)
        output.append(dict(did=r['did'],base=r['base'],**labels))
        if picks:events.append(dict(did=r['did'],tid=r['tid'],db=db,q=r['q'],base=r['base'],before=base,previous=before.get('history'),choices={m:r['sqls'][k] for m,k in picks.items()},labels=labels))
    by=defaultdict(list)
    for o in output:by[o['did']].append(o)
    def tally(p):return [sum(not a and b for a,b in p),sum(a and not b for a,b in p)]
    def compare(a,b):
        return dict(qm=tally([(r[a],r[b]) for r in output]),im=tally([(all(r[a] for r in rr),all(r[b] for r in rr)) for rr in by.values()]))
    result={m:compare('base',m) for m in modes}
    result['incremental']=compare('no_history','history')
    write(H/f'confirm_{split}_{ds}.json',dict(n=len(output),dialogs=len(by),scores=result,events=events))
    print(result,flush=True)
if __name__=='__main__':
    ds,split=sys.argv[1:3];confirm(ds,inputs(ds) if split=='train' else dev_rows(ds),split)
