import json
from pathlib import Path
from collections import defaultdict,Counter
H=Path(__file__).resolve().parent
import os
if os.environ.get("CHOOSE")=="1":H=H/"choose"
def read(p):return json.loads(p.read_text())
def report(ds,path):
    rows=read(path)
    groups=defaultdict(list)
    sites=[r for r in rows if r['trigger']]
    for r in rows:groups[r['did']].append(r)
    assert (len(groups),len(rows),len(sites))==dict(sparc=(422,1203,96),cosql=(293,1007,54))[ds]
    out={'status':dict(Counter(r['status'] for r in sites))}
    for k in ('six','vote','direct'):
        out[k]=dict(qm=sum(r['ts'][k] for r in rows),im=sum(all(r['ts'][k] for r in g) for g in groups.values()),trigger=sum(r['ts'][k] for r in sites))
    for a,b in [('direct','vote'),('direct','six'),('vote','six')]:
        q=[int(r['ts'][a])-int(r['ts'][b]) for r in rows]
        d={k:int(all(r['ts'][a] for r in g))-int(all(r['ts'][b] for r in g)) for k,g in groups.items()}
        out[a+'-'+b]={'qm':[q.count(1),q.count(-1)],'im':[[k for k,v in d.items() if v==i] for i in [1,-1]]}
    out['matching']=dict(Counter(str(r.get('matches')) for r in sites))
    out['match_effect']=dict(Counter((str(r.get('matches'))+':'+str(int(r['ts']['direct'])-int(r['ts']['vote']))) for r in sites))
    return out
all_data={}
for ds in ['sparc','cosql']:
    files=sorted(H.glob(f'scored_{ds}_*.json'))
    calls=read(H/f'final_{ds}.json')
    rows=read(files[-1])
    for i,r in enumerate(rows):
        if r['trigger']:
            c=calls[f"{r['did']}.{r['tid']}"]['witness']
            assert r['tid'] and c['previous']==rows[i-1]['direct']
    for name,p in [('fixed',files[0]),('rolling',files[-1])]:
        print(ds,name)
        all_data[ds+'_'+name]=report(ds,p)
        print(all_data[ds+'_'+name])
(H/'results.json').write_text(json.dumps(all_data,indent=2))
