"""Evaluate complete affected suffixes with the frozen historical end-to-end selector."""
import itertools
import math
import pickle
import sys
from collections import Counter
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(next(HERE.parent.glob('e482_*'))))
CLI=sys.argv[1:]
from score482 import ARCHIVE,VARIANTS,chains,count_pairs,frozen_system,label,mirror,read,snapshots,sqls,write
from common479 import groups

DESIGN={'control':('head_control','low_control'),'reset':('head_control','low_reset'),
        'reverse':('head_node','low_control'),'swap':('head_node','low_node'),'hybrid':('head_node','low_reset')}
ARMS=(*DESIGN,'gated')
VARIANTS['balanced']=('archive',*ARMS)

def flips(items):
    items=list(items)
    return [sum(x and not y for x,y in items),sum(y and not x for x,y in items)]

def run(ds):
    plan={p['did']:p for p in read(HERE/f'plan_{ds}.json')['panel']}
    table=list(mirror(ds))
    second={r['did']:r for r in table if r['tid']==1}
    events={};active=[]
    for d in snapshots(ds):
        did=d['did']
        if did not in plan:continue
        p=plan[did];h,l=p['pair']
        clusters=groups(ds,d['db'],second[did]['sqls'],[k for k in range(7) if k not in (h,l)])
        gate=len(clusters)>=2 and len(clusters[0])<=3
        if gate:active.append(did)
        legs={v:read(HERE/f'{ds}-{did}-{v}.json') for v in set(itertools.chain.from_iterable(DESIGN.values()))}
        for name,v in legs.items():
            assert v['did']==did and v['db']==d['db'] and len(v['sqls'])==len(d['turns'])-1 and v['slot']==(h if name.startswith('head') else l)
        for tid,t in enumerate(d['turns'][1:],1):
            arms={}
            for a,(x,y) in DESIGN.items():
                raw=sqls(chains(t));raw[h]=legs[x]['sqls'][tid-1];raw[l]=legs[y]['sqls'][tid-1]
                arms[a]=dict(sqls=raw,requests={h:x,l:y})
            arms['gated']=arms['hybrid' if gate else 'control']
            events[did,tid]=dict(arms=arms)
    system=frozen_system()
    rows=label(ds,'balanced',system,pickle.loads((ARCHIVE/'candidate_cache.pkl').read_bytes()),plan,events,table)
    write(HERE/f'paired_{ds}.json',rows)
    suffix=[r for r in rows if r['tid']]
    stats={}
    for a in ARMS:
        counts={}
        for name,group in [('all',suffix),('boundary',[r for r in suffix if r['tid']==1]),('later',[r for r in suffix if r['tid']>1])]:
            pair_ct=0;ent=0
            for r in group:
                g=[(system.exq(s,r['db']) or {}).get('sig') if s else None for s in r['arms'][a]['slots']]
                freq=Counter(v for v in g if v is not None);n=sum(freq.values())
                ent-=sum((v/n)*math.log(v/n) for v in freq.values())
                flags=r['coverage'][a]
                pair_ct+=sum(not flags[j] and not flags[k] and g[j] is not None and g[j]==g[k] for j,k in itertools.combinations(range(7),2))
            counts[name]=dict(n=len(group),qm=flips((r['labels'][a]['ts'],r['labels']['control']['ts']) for r in group),
                coverage=flips((any(r['coverage'][a]),any(r['coverage']['control'])) for r in group),
                receivers=flips((r['coverage'][a][k],r['coverage']['control'][k]) for r in group for k in plan[r['did']]['pair']),
                entropy=ent/len(group) if group else None,wrong_pairs=pair_ct)
        stats[a]=counts
    compare={f'{a}-{b}':count_pairs(rows,a,b)['metrics'] for a,b in [('control','archive'),('reset','control'),('reverse','control'),('swap','control'),('hybrid','control'),('hybrid','reset'),('hybrid','swap'),('gated','control')]}
    write(HERE/f'result_{ds}.json',dict(dialogues=len(plan),gated=active,stats=stats,compare=compare))
if __name__=='__main__':run(CLI[0])
