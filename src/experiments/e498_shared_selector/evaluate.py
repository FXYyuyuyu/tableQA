"""Database-held-out ranking with paired, full-dialogue scoring."""
import json,itertools,sys
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
H=Path(__file__).resolve().parent
FAM={0,3,4}
def read(p):return json.loads(p.read_text())
def stats(train):
    den=np.zeros((7,7));num=den.copy();prec=np.zeros((7,2))
    for r in train:
        if not r['tid']:continue
        prec+=r['precision']
        group={k:j for j,c in enumerate(r['g']) for k in c['slots']}
        for a,b in itertools.combinations_with_replacement(group,2):
            den[a,b]+=1;den[b,a]=den[a,b]
            if group[a]==group[b] and not r['flags'][a] and not r['flags'][b]:
                num[a,b]+=1;num[b,a]=num[a,b]
    return num/np.maximum(den,1),(prec[:,0]+1)/(prec[:,1]+2),prec

def vector(r,c):
    sizes=[len(x['slots']) for x in r['g']]
    t=c['trans'];k=c['slots'];n=len(k)
    return [n,n/sum(sizes),max(sizes),len(sizes),int(c['base']),c['empty'],c['cols'],c['stability'],c['cue'],r['ref'],c['keep'],
            max((a for a,b in t),default=0),max((b for a,b in t),default=0)]+[i in k for i in range(7)]+c['projection']
def samples(rows):
    return [(vector(r,c),c['y']) for r in rows if r['tid'] and len(r['g'])>1 and r['bi']>=0 for c in r['g']]

def predict(train,test):
    matrix,precision,decl_counts=stats(train)
    # In tied contests, compare bad agreements only to other observed agreements.
    agree=np.zeros((7,7));wrong=np.zeros((7,7))
    for r in train:
        cs=r['g']
        if not r['tid'] or len(cs)<2 or len(cs[0]['slots'])!=len(cs[1]['slots']):continue
        for c in cs:
            if len(c['slots'])!=len(cs[0]['slots']):continue
            for a,b in itertools.combinations(c['slots'],2):
                agree[a,b]+=1
                wrong[a,b]+=int(not r['flags'][a] and not r['flags'][b])
    pooled=wrong.sum()/max(1,agree.sum())
    conditional=(wrong+10*pooled)/(agree+10)
    flat=matrix[np.triu_indices(7,1)].mean()
    # Pool structured declarations by decomposition family on fitting databases only.
    for family in ([0,3,4],[1],[2],[5],[6]):
        correct,total=decl_counts[family].sum(axis=0)
        precision[family]=(correct+1)/(total+2)
    arr,lab=zip(*samples(train))
    models={'logistic':make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=300)),
            'boost':HistGradientBoostingClassifier(max_iter=80,max_leaf_nodes=8,min_samples_leaf=25,random_state=0)}
    for model in models.values():model.fit(arr,lab)
    ret=[]
    for r in test:
        cs=r['g'];base=r['base'];bi=r['bi']
        arms=['conditional','validated_carry','flat_penalty','penalty','tie_penalty','complete_fields','belief','overlap','fields','grounded']+list(models)
        y=dict.fromkeys(arms,base);pick={}
        anchor=r['anchor']
        if anchor is not None:y['grounded']=r['flags'][anchor]
        y['validated_carry']=y['grounded']
        if anchor is not None and anchor!=r['seed']:
            cohort=next((c['slots'] for c in cs if anchor in c['slots']),[])
            if not any(matrix[a,b]<=np.median(matrix[np.triu_indices(7,1)]) for a,b in itertools.combinations(cohort,2)):
                y['validated_carry']=base if r['seed'] is None else r['flags'][r['seed']]
        if not r['tid']:beliefs={'belief':[],'overlap':[]}
        if cs:
            sizes=np.array([len(c['slots']) for c in cs],float)
            for arm,prior in list(beliefs.items()):
                v=sizes.copy()
                if r['ref'] and len(prior):
                    for j,c in enumerate(cs):
                        compat=[(a+b)/2 if arm=='belief' else a for a,b in c['trans']]
                        v[j]*=1+np.dot(prior,compat)
                beliefs[arm]=v/v.sum()
                if r['tid'] and bi>=0 and sizes[bi]==max(sizes) and v.max()>v[bi]+1e-8:
                    pick[arm]=int(v.argmax())
            if r['tid'] and bi>=0 and len(cs)>1:
                penalties=[sum(matrix[a,b] for a,b in itertools.combinations(c['slots'],2)) for c in cs]
                flat_scores=sizes-flat*sizes*(sizes-1)/2
                if sizes[bi]==max(sizes) and flat_scores.max()>flat_scores[bi]+1e-8:pick['flat_penalty']=int(flat_scores.argmax())
                v=sizes-penalties
                if sizes[bi]==max(sizes) and v.max()>v[bi]+1e-8:pick['penalty']=int(v.argmax())
                if 'penalty' in pick and sizes[pick['penalty']]==sizes[bi]:pick['tie_penalty']=pick['penalty']
                tied=[j for j,c in enumerate(cs) if len(c['slots'])==sizes.max()]
                if bi in tied and len(tied)>1:
                    cost={j:sum(conditional[a,b] for a,b in itertools.combinations(cs[j]['slots'],2)) for j in tied}
                    least=min(cost,key=cost.get)
                    if cost[least]<cost[bi]-1e-8:pick['conditional']=least
                for arm,model in models.items():
                    scores=model.predict_proba([vector(r,c) for c in cs])[:,1]
                    if scores.max()>scores[bi]+1e-8:pick[arm]=int(scores.argmax())
                if r['complete']:
                    k,donors=max(r['complete'],key=lambda pair:sum(precision[d] for d in pair[1]))
                    if max(precision[d] for d in donors)>=0.5:y['complete_fields']=r['flags'][k]
                if r['fields']:
                    k,donors=max(r['fields'],key=lambda pair:sum(precision[d] for d in pair[1]))
                    if max(precision[d] for d in donors)>=0.5:y['fields']=r['flags'][k]
        else:beliefs={'belief':[],'overlap':[]}
        for a,j in pick.items():y[a]=cs[j]['y']
        y['combined']=y['grounded'] if anchor is not None else y['penalty']
        ret.append(dict(did=r['did'],tid=r['tid'],db=r['db'],base=base,**y))
    return ret
def summarize(rows):
    scores={}
    for a in rows[0].keys()-{'did','db','tid','base'}:
        def flip(x):return [sum(not u and v for u,v in x),sum(u and not v for u,v in x)]
        by=defaultdict(list)
        for r in rows:by[r['did']].append((r['base'],r[a]))
        scores[a]=[flip([x for g in by.values() for x in g]),flip([(all(x),all(y)) for x,y in map(lambda g:zip(*g),by.values())])]
    return scores
def marginal(rows,b,a):
    return summarize([dict(db=r['db'],did=r['did'],tid=r['tid'],base=r[b],change=r[a]) for r in rows])['change']
def diagnose(rows,mat):
    count=Counter();pattern=Counter()
    for r in rows:
        if not r['tid']:continue
        if r['miss']:
            count['miss']+=1
            diffs=r['diff']
            if diffs:
                best=min(diffs,key=lambda d:(len(d),tuple(d)))
                pattern[','.join(map(str,best)) or 'same']+=1
                for j in range(5):
                    if any(j in d for d in diffs):count['any_'+str(j)]+=1
                    if [j] in diffs:count['only_'+str(j)]+=1
            else:count['no_comparison']+=1
        if r['bi']<0:continue
        slots=r['g'][r['bi']]['slots']
        key='miss' if r['miss'] else 'right' if r['base'] else 'all_wrong'
        count[key+'_mapped']+=1
        if len(set(slots)&FAM)>=2:count[key+'_2family']+=1
        if len(set(slots)&FAM)>len(slots)/2 and len(set(slots)&FAM)>=2:count[key+'_majorityfamily']+=1
        if len(set(slots)&FAM)==3:count[key+'_3family']+=1
    return dict(counts=count,closest=pattern)
def run(ds):
    train,dev=[read(H/f'features_{split}_{ds}.json') for split in ('train','dev')]
    for split,rows in [('train',train),('dev',dev)]:
        seedrows=read(next(H.parent.glob('e496*/edit_'+split+'_'+ds+'.json')))['events']
        seedmap={e['i']:e['picks'].get('current_unstratified') for e in seedrows}
        for i,r in enumerate(rows):r['seed']=seedmap.get(i)
        supplements=read(H/f'fields_{split}_{ds}.json')
        assert len(rows)==len(supplements)
        for r,f in zip(rows,supplements):
            r['complete']=f['options']
            assert len(r['g'])==len(f['projection'])
            for c,proj in zip(r['g'],f['projection']):c['projection']=proj
    folds=GroupKFold(5);oof=[];foldscore=[]
    for tr,te in folds.split(train,groups=[r['db'] for r in train]):
        a=[train[i] for i in tr];b=[train[i] for i in te]
        assert not {r['db'] for r in a}&{r['db'] for r in b}
        predicted=predict(a,b);oof.extend(predicted);foldscore.append(summarize(predicted))
    # Only training databases disjoint from development are used for dev scoring.
    fit=[r for r in train if r['db'] not in {x['db'] for x in dev}]
    result=predict(fit,dev);mat,precision,n=stats(train)
    out=dict(matrix=mat.tolist(),precision=precision.tolist(),decl_counts=n.tolist(),folds=foldscore,
             oof=summarize(oof),dev=summarize(result),marginal={s:{b+' to '+a:marginal(rows,b,a) for b,a in [('grounded','validated_carry'),('grounded','combined'),('penalty','combined'),('flat_penalty','penalty')]} for s,rows in [('train',oof),('dev',result)]},train_db_fit_dev=len({x['db'] for x in fit}),
             diagnostic={s:diagnose(x,mat) for s,x in [('train',train),('dev',dev)]})
    out['field_scope']={s:{k:[sum(bool(r[k]) for r in x),sum(r['miss'] and any(r['flags'][i] for i,_ in r[k]) for r in x)] for k in ('fields','complete')} for s,x in [('train',train),('dev',dev)]}
    out['flips']={s:[r for r in x if any(r[a]!=r['base'] for a in ('penalty','combined','belief','fields','complete_fields','logistic','boost'))] for s,x in [('train',oof),('dev',result)]}
    (H/f'result_{ds}.json').write_text(json.dumps(out,indent=1))
if __name__=='__main__':run(sys.argv[1])
