import json
from pathlib import Path
import sys
import numpy as np

OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent/'e398_followup_ties'))
from review import load,dialogues

if __name__=='__main__':
    cache,em=load()
    report={}
    cost=np.zeros((7,2))
    for ds in ('sparc','cosql'):
        lost=np.zeros((7,2),int)
        n=t=0
        for d in dialogues(ds,cache,em):
            a=np.array([[l['ts'] for l in r['lab']] for r in d],bool)
            base=a.any(axis=1)
            for i in range(7):
                keep=np.delete(a,i,axis=1).any(axis=1)
                lost[i]+=np.array([base.all() and not keep.all(),(base & ~keep).sum()])
            n+=1
            t+=len(d)
        cost+=lost/np.array([n,t])/2
        report[ds]=dict(dialogues=n,turns=t,loss_by_slot=lost.tolist())
    chosen=min(range(7),key=lambda i:(cost[i,0],cost[i,1],i))
    report['omit']='P'+str(chosen+1)
    (OUT/'budget_choice.json').write_text(json.dumps(report,indent=2))
    print(report)
