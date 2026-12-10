from novelty import *
from guard import submit
import math
ARMS=('blind','first','both')
def diversity(ds,db,sql,flags):
    gs=groups(ds,db,sql);size=sum(map(len,gs))
    return dict(covered=int(any(flags)),wrong_pairs=sum(sum(not flags[j] for j in g)*(sum(not flags[j] for j in g)-1)//2 for g in gs),
                entropy=-sum((len(g)/size)*math.log(len(g)/size) for g in gs) if size else 0)
def dev_labels(ds):
    base=read(next(X.glob('e422*/paired_dev_'+ds+'.json')))
    graded=read(H/'dev'/f'paired_{ds}.json');pred=read(H/'dev'/f'final_{ds}.json')
    meta=read(next(X.glob('e273*/cache_dev_e335ng_'+ds[0]+'.json')))
    result=[]
    for i,(r,g,m) in enumerate(zip(base,graded,meta)):
        assert (r['did'],r['tid'],r['db'])==(g['did'],g['tid'],g['db'])==(str(m['did']),m['tid'],m['db'])
        if not r['tid']:state={}
        o=dict(did=r['did'],base=r['after']['ts'])
        for a in ('typed_select',*ARMS):
            s=pred[a][i];db=r['db'];final,state[a],_=submit(m['q'],s,dbpath(ds,db),state.get(a))
            if a=='typed_select':assert final==r['sql'];continue
            if final==r['sql']:o[a]=o['base']
            elif final==s:o[a]=g['arms'][a]['final']['ts']
            else:
                sys.path.insert(0,str(next(X.glob('e434_*'))))
                from score_experiments import score_job
                o[a]=score_job(('dev',ds,db,final,m['gold']))[1]['ts']
        result.append(o)
    assert len(result)==len(base)
    return result,graded
def summary(ds,split):
    if split=='train':
        res=read(H/f'online_{ds}_native.json')
        by={e['i']:e for e in res['events']}
        score={a:res['scores']['swap_'+a] for a in ARMS};score['incremental']=res['scores']['swap_both_vs_swap_first']
        orig=read(next(X.glob('e448*/calibration_'+ds+'.json')))
    else:
        rows,graded=dev_labels(ds);score={a:paired(rows,'base',a) for a in ARMS};score['incremental']=paired(rows,'first','both')
        orig=read(H/f'dev_sql_{ds}.json')
        for i,g in enumerate(graded):orig[i]['flags']=g['arms']['typed_select']['slots']
        by=defaultdict(dict)
        for a in ARMS:
            for key,s in read(H/'dev'/f'slot_{ds}_{a}.json').items():
                i=int(key);by[i].setdefault('sql',{})[a]=s;by[i].setdefault('aux',{})[a]=graded[i]['arms'][a]['slots'][6]
    panel=read(H/f"panel_{'dev_' if split=='dev' else ''}{ds}_native.json")
    stats=Counter();div={a:Counter() for a in ARMS};gain=[]
    for r in panel['rows']:
        db,i=r['db'],r['i'];e=by[i];ref=orig[i]
        for a in ARMS:
            s=e['sql'][a];ok=e['aux'][a]
            div[a].update(diversity(ds,db,ref['sqls'][:6]+[s],ref['flags'][:6]+[ok]))
            stats[a+'_correct']+=int(ok)
        stats['slot_wins']+=int(not e['aux']['first'] and e['aux']['both'])
        stats['slot_losses']+=int(e['aux']['first'] and not e['aux']['both'])
        fs=[tuple(w['binding']) for w in r['witness']]
        if any(f in donor_filters(ds,db,e['sql']['blind']) for f in fs):stats['blind_has']+=1
        om=[f for f in fs if missing(ds,db,e['sql']['blind'],f)]
        if om:
            stats['blind_missing']+=1
            if any(material(ds,db,e['sql']['both'],f) for f in om):stats['newly_adopted']+=1
        gain.append(dict(did=r['did'],tid=r['tid'],winner=e['aux'],sql=e['sql']))
    return dict(n=len(panel['rows']),eligible=panel['eligible'],stats=stats,diversity=div,scores=score,events=gain)
if __name__=='__main__':
    result={f'{s}_{d}':summary(d,s) for d in ('sparc','cosql') for s in ('train','dev')}
    write(H/'summary.json',result)
