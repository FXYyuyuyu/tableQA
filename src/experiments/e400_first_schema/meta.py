"""Projection-compatible execution clusters and a held-out-database projection selector."""
import hashlib
import json
import re
from collections import Counter,defaultdict
from math import prod

from sklearn.linear_model import LogisticRegression
from selection import OUT, dialogues, load, scored, words

def compatible(a,b):
    rows,n=a
    wide,m=b
    if not rows or not wide or len(rows)!=len(wide) or len(rows)>=20000 or n>=m:return False
    pools=[]
    for i in range(n):
        col=Counter(r[i] for r in rows)
        pools.append([j for j in range(m) if col==Counter(r[j] for r in wide)])
    if not all(pools) or prod(map(len,pools))>4096:return False
    from itertools import product
    return any(len(set(p))==n and tuple(sorted(tuple(r[j] for j in p) for r in wide))==rows for p in product(*pools))

def components(r):
    by=defaultdict(list)
    for k,s in enumerate(r['sig']):
        if s is not None:by[s].append(k)
    groups=list(by.values());parent=list(range(len(groups)))
    def root(i):
        while i!=parent[i]:i=parent[i]
        return i
    for i,a in enumerate(by):
        for j,b in enumerate(by):
            if i!=j and root(i)!=root(j) and compatible(a,b):parent[root(i)]=root(j)
    union=defaultdict(list)
    for i,g in enumerate(groups):union[root(i)].extend(g)
    return list(union.values())

def feature(r,k):
    import sqlglot
    from sqlglot import exp
    try:
        ast=sqlglot.parse_one(r['sql'][k],read='sqlite')
        cols=[c.unalias().name for c in ast.expressions]
    except (AttributeError,sqlglot.errors.SqlglotError):cols=[]
    q=r['q'].lower(); tokens=set(words(q))
    mention=sum(bool(words(c)) and set(words(c))<=tokens for c in cols)
    width=r['sig'][k][1] if r['sig'][k] and r['sig'][k][0] else len(cols)
    width=min(12,width)
    return [r['sig'].count(r['sig'][k])/7,width/6,mention/4,int('*' in cols),max(0,len(cols)-mention)/6,
            *[float(r['sig'][j]==r['sig'][k]) for j in range(7)],
            *[width/6*int(bool(re.search(p,q))) for p in (r'\bwho\b',r'\b(?:id|ids|identifiers?)\b',r'\bnames?\b',r'\b(?:all|detail|information)\b',r'\band\b',r'\b(?:each|every)\b')],
            (width/6)*int(r['j']>0)]

def main():
    cache,em=load();report={}
    for ds in ('sparc','cosql'):
        observations=[];counts=Counter()
        for seq in dialogues(ds,cache,em):
            for r in seq:
                k=r['k'];comps=components(r);top=min(comps,key=lambda g:(-len(g),k not in g,min(g))) if comps else []
                covered=any(l['ts'] for l in r['lab'])
                inside=any(r['lab'][j]['ts'] for j in top)
                correct=r['lab'][k]['ts']
                counts['n']+=1;counts['base_correct']+=correct
                counts['missed_covered']+=covered and not correct
                counts['missed_in_top']+=inside and not correct
                counts['missed_in_top_already_contains_baseline']+=inside and not correct and k in top
                counts['correct_displaced']+=correct and not inside
                counts['oracle_correct']+=inside
                # One actual SQL per distinct exact signature. Retain the baseline representative in its own group.
                seen={r['sig'][k]};features={}
                base=feature(r,k)
                for j in sorted(top):
                    s=r['sig'][j]
                    if s in seen:continue
                    seen.add(s);f=feature(r,j)
                    features[j]=[a-b for a,b in zip(f,base)]+[float(k in top),len(top)/7]
                observations.append((r,features))
        events=[];rows=[];folds=[]
        def fold(db):return int.from_bytes(hashlib.sha256(db.encode()).digest()[:4],'big')%5
        for i in range(5):
            X=[];y=[]
            for r,feats in observations:
                if fold(r['db'])==i:continue
                b=r['lab'][r['k']]['ts']
                for j,x in feats.items():
                    if r['lab'][j]['ts']!=b:X.append(x);y.append(int(not b))
            model=LogisticRegression(C=1.0,max_iter=1000).fit(X,y)
            folds.append(dict(fold=i,train_win=sum(y),train_loss=len(y)-sum(y)))
            for r,feats in observations:
                if fold(r['db'])!=i:continue
                k=r['k'];choice=k
                if feats:
                    js=list(feats);probs=model.predict_proba(list(feats.values()))[:,1];j=int(probs.argmax())
                    if probs[j]>=0.8:choice=js[j]
                if choice!=k:events.append(dict(did=r['did'],tid=r['j'],db=r['db'],q=r['q'],before=r['sql'][k],after=r['sql'][choice],old=r['lab'][k],new=r['lab'][choice],score=float(max(probs))))
                rows.append(dict(did=r['did'],baseline=r['lab'][k],alternative=r['lab'][choice]))
        report[ds]=dict(counts=counts,folds=folds,events=events,metrics=scored(rows,'alternative','baseline'))
        print(ds,counts,report[ds]['metrics']['QM-TS'],flush=True)
    (OUT/'meta_report.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':main()
