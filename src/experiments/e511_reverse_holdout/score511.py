import sys,pickle
from pathlib import Path
HERE=Path(__file__).resolve().parent
ds=sys.argv[1]
sys.path.insert(0,str(next(HERE.parent.glob('e510_*'))))
from score510 import VARIANTS,label,read,write,frozen_system,snapshots,chains,sqls,mirror,ARCHIVE,count_pairs,flips
plan={p['did']:p for p in read(HERE/f'plan_{ds}.json')}
events={}
for d in snapshots(ds):
    did=d['did']
    if did not in plan:continue
    h,l=plan[did]['pair']
    legs={a:read(HERE/f'{ds}-{did}-{a}.json')['sqls'] for a in ('reverse','control')}
    for tid,t in enumerate(d['turns'][1:],1):
        arms={}
        for a,v in legs.items():
            s=sqls(chains(t));s[h]=v[tid-1]
            arms[a]=dict(sqls=s,requests={h:a})
        events[did,tid]=dict(arms=arms)
VARIANTS['511']=('archive','control','reverse')
rows=label(ds,'511',frozen_system(),pickle.loads((ARCHIVE/'candidate_cache.pkl').read_bytes()),plan,events,list(mirror(ds)))
write(HERE/f'paired_{ds}.json',rows)
result={a+'-'+b:count_pairs(rows,a,b) for a,b in [('reverse','control'),('control','archive')]}
for name,rs in [('second',[r for r in rows if r['tid']==1]),('later',[r for r in rows if r['tid']>1])]:
    result[name]=dict(n=len(rs),qm=flips((r['labels']['reverse']['ts'],r['labels']['control']['ts']) for r in rs),
        slot=flips((r['coverage']['reverse'][plan[r['did']]['pair'][0]],r['coverage']['control'][plan[r['did']]['pair'][0]]) for r in rs))
write(HERE/f'result_{ds}.json',result)
