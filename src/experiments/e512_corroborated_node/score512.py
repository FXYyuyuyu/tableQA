import sys,pickle
from pathlib import Path
HERE=Path(__file__).resolve().parent
ds=sys.argv[1]
sys.path.insert(0,str(next(HERE.parent.glob('e510_*'))))
from score510 import VARIANTS,label,read,write,frozen_system,snapshots,chains,sqls,mirror,ARCHIVE,count_pairs,flips
from common479 import signature
table=list(mirror(ds))
by_key={(r['did'],r['tid']):r for r in table}
modes=('control','reverse','backed')
plan={p['did']:p for p in read(HERE/f'plan_{ds}.json')}
events={}
for d in snapshots(ds):
    did=d['did']
    if did not in plan:continue
    h,l=plan[did]['pair']
    legs={a:read(HERE/f'{ds}-{did}-{a}.json')['sqls'] for a in ('reverse','control')}
    # Six unaltered slots are available before deciding whether H receives the new history.
    def signatures(t):
        return [signature(ds,d['db'],s) for s in by_key[did,t]['sqls']]
    prev=signatures(0)
    # Only read the six actual first-wave candidates on the second question.
    slots=[k for k in range(7) if k!=h]
    curr={k:signature(ds,d['db'],by_key[did,1]['sqls'][k]) for k in slots}
    donor=curr[l]
    votes=sum(v==donor for v in curr.values())
    backed=(donor is not None and votes<=3 and any(curr[k]==donor and prev[k] is not None and prev[k]!=prev[l] for k in slots if k!=l))
    plan[did]['backed']=backed
    for tid,t in enumerate(d['turns'][1:],1):
        arms={}
        for a,v in legs.items():
            s=sqls(chains(t));s[h]=v[tid-1]
            arms[a]=dict(sqls=s,requests={h:a})
        arms['backed']=arms['reverse' if backed else 'control']
        events[did,tid]=dict(arms=arms)
VARIANTS['512']=('archive',*modes)
rows=label(ds,'512',frozen_system(),pickle.loads((ARCHIVE/'candidate_cache.pkl').read_bytes()),plan,events,table)
write(HERE/f'paired_{ds}.json',rows)
result={a+'-'+b:count_pairs(rows,a,b) for a,b in [('reverse','control'),('control','archive'),('backed','control'),('backed','reverse')]}
result['activated']=[did for did,p in plan.items() if p['backed']]
for name,rs in [('second',[r for r in rows if r['tid']==1]),('later',[r for r in rows if r['tid']>1])]:
    result[name]=dict(n=len(rs),qm=flips((r['labels']['reverse']['ts'],r['labels']['control']['ts']) for r in rs),
        slot=flips((r['coverage']['reverse'][plan[r['did']]['pair'][0]],r['coverage']['control'][plan[r['did']]['pair'][0]]) for r in rs))
write(HERE/f'result_{ds}.json',result)
