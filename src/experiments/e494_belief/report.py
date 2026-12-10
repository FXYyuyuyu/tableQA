"""Apply final stateful submission guard, verify archived SQL and report matched comparisons."""
from belief import H,X,Path,sys,write,paired
from priors import read,ROOT
from common479 import groups
from guard import submit
ARMS=('blind','first','both')
def dev(ds):
    raw=read(next(X.glob('e273*/cache_dev_e335ng_'+ds[0]+'.json')))
    official=read(next(X.glob('e422*/paired_dev_'+ds+'.json')))
    paired_data=read(H/'dev'/f'paired_{ds}.json');final=read(H/'dev'/f'final_{ds}.json')
    panel={r['i']:r for r in read(H/f'panel_dev_{ds}.json')['rows']}
    rows=[];events=[]
    assert len(raw)==len(official)==len(paired_data)
    for i,(m,r,g) in enumerate(zip(raw,official,paired_data)):
        assert (str(m['did']),m['tid'],m['db'])==(r['did'],r['tid'],r['db'])==(g['did'],g['tid'],g['db'])
        if not r['tid']:states={}
        o=dict(did=r['did'],tid=r['tid'],db=r['db'])
        for mode in ('typed_select',*ARMS):
            seq=final[mode];db=r['db']
            s,states[mode],_=submit(m['q'],seq[i],ROOT/'data'/ds/'database'/db/(db+'.sqlite'),states.get(mode))
            if mode=='typed_select':assert s==r['sql']
            if s==r['sql']:label=r['after']['ts']
            elif s==seq[i]:label=g['arms'][mode]['final']['ts']
            else:
                sys.path.insert(0,str(next(X.glob('e434_*'))))
                from score_experiments import score_job
                label=score_job(('dev',ds,db,s,m['gold']))[1]['ts']
            o['base' if mode=='typed_select' else mode]=label
        if i in panel:
            assert all(len(g['arms'][a]['slots'])==8 for a in ARMS)
            events.append(dict(i=i,did=r['did'],tid=r['tid'],db=r['db'],q=m['q'],covered=any(g['arms']['typed_select']['slots']),aux={a:g['arms'][a]['slots'][-1] for a in ARMS},final=o))
        rows.append(o)
    scores={a:paired(rows,'base',a) for a in ARMS}
    for a,b in [('blind','first'),('first','both'),('blind','both')]:scores[b+'_vs_'+a]=paired(rows,a,b)
    write(H/f'online_dev_{ds}.json',dict(scores=scores,events=events))
def summary():
    report={}
    for ds in ('sparc','cosql'):
        dev(ds)
        for split in ('train','dev'):
            data=read(H/(f'online_{ds}_full.json' if split=='train' else f'online_dev_{ds}.json'))
            events=data['events']
            entry=dict(n=len(events),scores=data['scores'],slot={a:sum(e['aux'][a] for e in events) for a in ARMS},new_coverage={a:sum(e['aux'][a] and not e['covered'] for e in events) for a in ARMS})
            entry['slot_both_vs_first']=[sum(e['aux']['both'] and not e['aux']['first'] for e in events),sum(not e['aux']['both'] and e['aux']['first'] for e in events)]
            if split=='train':
                special=[e for e in events if e['previous_special']]
                entry['special']=dict(n=len(special),slots={a:sum(e['aux'][a] for e in special) for a in ARMS},final={a:sum(e['final'][a] for e in special) for a in ARMS})
            report[split+'_'+ds]=entry
    write(H/'summary.json',report)
if __name__=='__main__':summary()
