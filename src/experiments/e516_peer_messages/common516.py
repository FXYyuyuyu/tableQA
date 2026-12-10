import itertools,json
from pathlib import Path
HERE=Path(__file__).resolve().parent
X=HERE.parent
def read(p):return json.loads(p.read_text())
def save(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=1))
def subset(ds):
    fs=read(next(X.glob(f'e498*/features_train_{ds}.json')))
    train=[r for r in fs if r['tid']]
    counts={}
    for a,b in itertools.combinations(range(7),2):
        counts[a,b]=sum(not r['flags'][a] and not r['flags'][b] and any(a in g['slots'] and b in g['slots'] for g in r['g']) for r in train)
    rank=sorted((sum(counts[p] for p in itertools.combinations(ks,2)),ks) for ks in itertools.combinations(range(7),4))
    return rank[0][1],dict(n=len(train),pairs={f'{a+1}-{b+1}':n for (a,b),n in counts.items()},ranking=[(n,[k+1 for k in ks]) for n,ks in rank])
