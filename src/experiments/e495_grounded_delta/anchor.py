"""Disambiguation attributable to a new condition requires two initially nonempty parents."""
from probe import *
def evaluate(ds,split):
    efile=read(H/f'lineage_{split}_{ds}.json')
    pool=read(next(X.glob('e448*/calibration_'+ds+'.json'))) if split=='train' else read(H/f'dev_sql_{ds}.json')
    base=read(next(X.glob('e422*/paired_'+split+'_'+ds+'.json')))
    if split=='dev':
        for r,g in zip(pool,read(next(X.glob('e492*/dev/paired_'+ds+'.json')))):r['flags']=g['arms']['typed_select']['slots']
    out=[dict(did=r['did'],base=r['after']['ts'],soft=r['after']['ts'],hard=r['after']['ts']) for r in base]
    events=[]
    for e in efile['events']:
        signs={int(t['after'][0]==0) for c in e['conditions'] for t in c['tests'] if all(t['before']) and t['only_one']}
        if len(signs)!=1:continue
        i=e['i'];r=pool[i];db=base[i]['db'];ps=pool[i-1]['sqls']
        j=next(iter(signs));src=groups(ds,db,ps)[j];gs=groups(ds,db,r['sqls']);current=signature(ds,db,base[i]['sql'])
        if not gs:continue
        bonus=[len(set(src)&set(g))/len(g) for g in gs]
        b=next((k for k,g in enumerate(gs) if signature(ds,db,r['sqls'][g[0]])==current),None)
        if b is not None:
            margins=[bonus[k]-bonus[b]-max(0,len(gs[b])-len(g)) for k,g in enumerate(gs)]
            k=max(range(len(gs)),key=lambda k:margins[k])
            if margins[k]>0:out[i]['soft']=r['flags'][gs[k][0]]
        restricted=groups(ds,db,r['sqls'],src)
        if restricted:out[i]['hard']=r['flags'][restricted[0][0]]
        events.append(dict(q=e['q'],did=e['did'],tid=e['tid'],preferred=j,prior_correct=e['prev'][j][1],other_correct=e['prev'][1-j][1],**{k:out[i][k] for k in ('base','hard','soft')}))
    write(H/f'anchor_{split}_{ds}.json',dict(n=len(events),scores={k:paired(out,'base',k) for k in ('soft','hard')},cases=events))
if __name__=='__main__':
    for s in ('train','dev'):
        for d in ('sparc','cosql'):evaluate(d,s)
