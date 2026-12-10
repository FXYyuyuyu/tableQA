"""Select an equal-size portfolio on train, evaluate fixed choice on dev."""
from collections import Counter
from run import *
import sys
sys.path.insert(0,str(H))
from score import signature
ARMS=['0000','0010','1000','1010','1101','1111','view','viewback']
def run(ds,split):
    data=read(H/f'result_{split}_{ds}.json')['rows']
    f=read(next(X.glob('e498*/features_'+split+'_'+ds+'.json')))
    _,_,pool,_=sources(ds,split)
    out={}
    def winner(sigs):
        counts=Counter(s for s in sigs if s is not None)
        return next((j for j,s in enumerate(sigs) if s in counts and counts[s]==max(counts.values())),None)
    for a,slot in itertools.product(ARMS,range(7)):
        c=Counter()
        for idx,arms in data.items():
            i=int(idx);r=f[i];sigs=[signature(ds,r['db'],s) for s in pool[i]['sqls']];old=r['flags'];j=winner(sigs);before=bool(j is not None and old[j]);now=old.copy()
            sigs[slot]=signature(ds,r['db'],arms[a]['sql']);now[slot]=arms[a]['y']
            j=winner(sigs);after=bool(j is not None and now[j]);c['win']+=after and not before;c['loss']+=before and not after
            c['gain']+=any(now) and not any(old);c['lost']+=any(old) and not any(now)
            c['marginal_correct']+=now[slot]-old[slot]
        out[a+'/'+str(slot+1)]=dict(c)
    return out
if __name__=='__main__':
    scores={s:{d:run(d,s) for d in ('sparc','cosql')} for s in ('train','dev')}
    def key(k):
        return (sum(scores['train'][d][k]['gain']-scores['train'][d][k]['lost'] for d in scores['train']),
                sum(scores['train'][d][k]['win']-scores['train'][d][k]['loss'] for d in scores['train']),
                sum(scores['train'][d][k]['marginal_correct'] for d in scores['train']))
    choice=max(scores['train']['sparc'],key=key)
    (H/'portfolio.json').write_text(json.dumps(dict(choice=choice,scores=scores),indent=1))
