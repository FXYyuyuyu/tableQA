from verify import *
from collections import Counter
n=int((H/'verified').read_text())
for ds in ('sparc','cosql'):
    calls=read(H/f'calls{n}_{ds}.json')
    rows=read(H/f'eval{n}'/f'paired_dev_{ds}.json')
    actions=Counter()
    for i,r in enumerate(rows):
        k=f"{r['did']}.{r['tid']}"
        if k not in calls:continue
        for a,b in [('delta','flat'),('witness','delta'),('witness','public'),('witness','question')]:
            h=json.loads(calls[k][a]['hint'].split('\n')[-1])
            kind='fallback' if 'comparison' in h else 'struct'
            if a=='witness' and b=='delta':kind+='-rows' if 'excess_examples' in h['database_observations_A_B'][0] else '-columns'
            if calls[k][a]['previous']!=calls[k][b]['previous'] and b!='question':kind='different_prefix'
            actions[a,b,kind,'eligible']+=1
            change=int(r['labels'][a]['ts'])-int(r['labels'][b]['ts'])
            actions[a,b,kind,change]+=1
    print(ds)
    for a,b,t,tag in actions:
        if tag=='eligible':print(a,b,t,*[actions.get((a,b,t,i),0) for i in ('eligible',1,-1)])
