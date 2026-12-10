"""Test cross-database evidence for the width of an already available answer."""
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from functools import lru_cache

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score

from manifest import OLD, OUT, ids, read
sys.path.insert(0,str(OLD))
from selection import catalog, dialogues, exp, load, query, scored

def tokens(text):
    text=re.sub(r'([a-z])([A-Z])',r'\1 \2',text)
    words=re.findall(r'[a-z0-9]+',text.lower())
    def singular(w):
        if len(w)>4 and w.endswith('ies'):return w[:-3]+'y'
        if len(w)>3 and w.endswith('s') and not w.endswith(('ss','us')):return w[:-1]
        return w
    return [singular(w) for w in words]

def shape(ds,db,sql):
    a=query(ds,db,sql)
    if a is None:return None
    tables=list(a.find_all(exp.Table))
    if len(tables)!=1:return None
    cols=[e.unalias() for e in a.expressions]
    wide=len(cols)==1 and isinstance(cols[0],exp.Star)
    if not wide and (not cols or not all(isinstance(c,exp.Column) for c in cols)):return None
    clone=a.copy();clone.set('expressions',[exp.Star()])
    return tables[0].name,clone.sql(),wide,tuple(c.sql() for c in cols)

@lru_cache(None)
def names(ds,db,table):
    roles={tuple(tokens(col)):'attribute' for col in catalog(ds)[db].get(table,set())}
    roles[tuple(tokens(table))]='entity'
    return sorted(((k,v) for k,v in roles.items() if k),key=lambda p:-len(p[0]))

def wording(ds,db,q,table):
    q=re.sub(r'''(["']).+?\1''',' value ',q)
    ts=tokens(q)
    out=[];i=0
    while i<len(ts):
        for key,role in names(ds,db,table):
            if tuple(ts[i:i+len(key)])==key:
                out.append(role);i+=len(key);break
        else:
            out.append('number' if ts[i].isdigit() else ts[i]);i+=1
    return ' '.join(out)

def library(ds,dbs):
    examples=set()
    for d in read(OUT.parents[2]/'data'/ds/'train.json'):
        db=d['database_id']
        if db not in dbs or not d['interaction']:continue
        t=d['interaction'][0];s=shape(ds,db,t['query'])
        if s:examples.add((db,wording(ds,db,t['utterance'],s[0]),s[2]))
    examples=sorted(examples)
    vec=TfidfVectorizer(ngram_range=(1,2),token_pattern=r'(?u)\b\w+\b')
    matrix=vec.fit_transform([x[1] for x in examples])
    def predict(text):
        sim=(matrix@vec.transform([text]).T).toarray().ravel()
        by=defaultdict(list)
        for i in np.flatnonzero(sim>=.45):by[examples[i][0]].append(i)
        votes=[]
        for db,indices in by.items():
            best=max(sim[i] for i in indices)
            votes.append((float(best),db,float(np.mean([examples[i][2] for i in indices if abs(sim[i]-best)<1e-10]))))
        votes=sorted(votes,key=lambda x:(-x[0],x[1]))[:5]
        return (float(np.mean([v[2] for v in votes])) if len(votes)>=3 else None),votes
    return predict

def proposal(ds,r):
    k=r['k'];sigs=r['sig'];base=shape(ds,r['db'],r['sql'][k])
    freq=Counter(s for s in sigs if s is not None)
    if not base or sigs[k] is None or freq[sigs[k]]!=max(freq.values()):return None
    rivals=defaultdict(list)
    for j,sql in enumerate(r['sql']):
        if sigs[j] is None or sigs[j]==sigs[k]:continue
        s=shape(ds,r['db'],sql)
        if s and s[:2]==base[:2] and s[2]!=base[2]:rivals[s[3]].append(j)
    if len(rivals)!=1:return None
    js=next(iter(rivals.values()))
    return min(js),base[2],wording(ds,r['db'],r['q'],base[0])

def summarize(events,rows):
    decisive=[e for e in events if e['base_ok']!=e['alt_ok']]
    tested=[e for e in decisive if e['p_wide'] is not None]
    labels=[int(e['base_wide']==e['base_ok']) for e in tested]
    switches=[e for e in events if e['switched']]
    return dict(metrics=scored(rows,'evidence','base'),dialogues=len(set(r['did'] for r in rows)),
                eligible=len(events),witnessed=sum(e['p_wide'] is not None for e in events),
                decidable=len(decisive),possible_wins=sum(e['alt_ok'] and not e['base_ok'] for e in decisive),
                scored_decidable=len(tested),auc=float(roc_auc_score(labels,[e['p_wide'] for e in tested])) if len(set(labels))==2 else None,
                switches=len(switches),changed_databases=sorted({e['db'] for e in switches}),
                strong_support=sum(e['p_wide'] is not None and (e['p_wide']>=.8 or e['p_wide']<=.2) for e in events),events=events)

def main():
    cache,em=load();report={}
    allowed=set(read(OUT/'manifest.json')['excluded_databases'])
    def fold(db):return int.from_bytes(hashlib.sha256(db.encode()).digest()[:4],'big')%5
    for ds in ('sparc','cosql'):
        hold=set(map(str,ids(ds,None))); primary=library(ds,allowed)
        folds={i:library(ds,{db for db in allowed if fold(db)!=i}) for i in range(5)}
        rows=defaultdict(list);events=defaultdict(list)
        for seq in dialogues(ds,cache,em):
            for r in seq:
                k=r['k'];chosen=k;target='confirmation' if r['did'] in hold else 'auxiliary'
                if r['j']==0:
                    assert (r['db'] not in allowed)==(target=='confirmation')
                    p=proposal(ds,r)
                    if p:
                        j,wide,text=p
                        predict=primary if target=='confirmation' else folds[fold(r['db'])]
                        prob,neighbors=predict(text)
                        assert all(v[1]!=r['db'] for v in neighbors)
                        if prob is not None and ((wide and prob<=.2) or (not wide and prob>=.8)):chosen=j
                        events[target].append(dict(did=r['did'],db=r['db'],q=r['q'],normalized=text,base_wide=wide,neighbors=neighbors,p_wide=prob,
                            baseline=r['sql'][k],alternative=r['sql'][j],base_ok=r['lab'][k]['ts'],alt_ok=r['lab'][j]['ts'],switched=chosen!=k))
                rows[target].append(dict(did=r['did'],base=r['lab'][k],evidence=r['lab'][chosen]))
        report[ds]={m:summarize(events[m],rr) for m,rr in rows.items()}
    (OUT/'evidence_report.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':main()
