"""Within-turn concordance, symmetric signed-margin ROC and held-fixed replay."""
import json
from collections import defaultdict
import numpy as np
from sklearn.metrics import roc_auc_score
from reverse import HERE,MODES,read
from evaluate import summarize

def gap(r,mode):return r['reps'][1]['scores'][mode]-r['reps'][0]['scores'][mode]

def discrimination(rows,mode):
    pairs=[r for r in rows if r['reps'][0]['y']!=r['reps'][1]['y']]
    signed=np.array([gap(r,mode)*(1 if r['reps'][1]['y'] else -1) for r in pairs])
    values=(signed>0)+0.5*(signed==0)
    dbs=defaultdict(list)
    for r,v in zip(pairs,values):dbs[r['db']].append(v)
    if not len(signed):return dict(n=0)
    sums=np.array([sum(a) for a in dbs.values()]);ns=np.array([len(a) for a in dbs.values()])
    idx=np.random.default_rng(503).integers(0,len(ns),(3000,len(ns)))
    ci=np.quantile(sums[idx].sum(1)/ns[idx].sum(1),[0.025,0.975]).tolist()
    roc=roc_auc_score([1]*len(signed)+[0]*len(signed),np.r_[signed,-signed])
    return dict(n=len(signed),right=int((signed>0).sum()),ties=int((signed==0).sum()),
                paired_auc=float(values.mean()),db_interval=ci,mirror_roc=float(roc))

def run(ds):
    train=read(HERE/f'scored_train_{ds}.json')
    cuts={mode:float(np.quantile([abs(gap(r,mode)) for r in train if r['tid'] and r['inc']>=0 and len(r['reps'])==2],0.90)) for mode in MODES}
    output=dict(cuts=cuts)
    for split in ('train','dev'):
        rows=train if split=='train' else read(HERE/f'scored_dev_{ds}.json')
        compete=[r for r in rows if len(r['reps'])==2]
        bins={'all':compete,'first':[r for r in compete if not r['tid']],
              'follow':[r for r in compete if r['tid']], 'pure_follow':[r for r in compete if r['tid'] and r['pure']]}
        disc={b:{m:discrimination(x,m) for m in MODES} for b,x in bins.items()}
        outcomes=[];changes=defaultdict(list)
        for r in rows:
            rec={k:r[k] for k in ('did','tid','db','base')}
            for mode in MODES:
                rec[mode]=r['base']
                if not r['tid'] or len(r['reps'])!=2 or r['inc']<0:continue
                delta=gap(r,mode)*(1 if r['inc']==0 else -1)
                if delta<=0 or delta<cuts[mode]:continue
                y=r['reps'][1-r['inc']]['y']
                rec[mode]=y
                changes[mode].append(dict(i=r['i'],did=r['did'],db=r['db'],tid=r['tid'],delta=delta,pure=r['pure'],old=r['base'],new=y))
            outcomes.append(rec)
        performance={}
        for mode,events in changes.items():
            for label,group in [('all',events),('pure',[e for e in events if e['pure']])]:
                w=sum(e['new'] and not e['old'] for e in group);l=sum(e['old'] and not e['new'] for e in group)
                performance[mode+'_'+label]=dict(n=len(group),correct=sum(e['new'] for e in group),wins=w,losses=l)
        output[split]=dict(eligible={b:len(x) for b,x in bins.items()},disc=disc,precision=performance,paired=summarize(outcomes),events=changes)
    (HERE/f'reverse_{ds}.json').write_text(json.dumps(output,indent=1))
    for split in ('train','dev'):
        v=output[split];print(ds,split,{b:(w['full']['n'],round(w['full']['paired_auc'],3)) for b,w in v['disc'].items()},v['precision']['full_all'],v['paired']['full'])

if __name__=='__main__':
    import sys
    run(sys.argv[1])
