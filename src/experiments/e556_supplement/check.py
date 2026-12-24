from devrows import *
import pickle
work=pickle.loads((E/'e548b_public_context/eval3/work_cache.pkl').read_bytes())
jobs=collections.defaultdict(list)
for (kind,a),v in work.items():
    if kind=='robust':jobs[a[0].split(':')[0],a[1]].append((a,v['value']))
for ds in ['sparc','cosql']:
    repaired=read(H/f'fixed_{ds}.json')
    xs=[]
    for i,(x,y,z) in enumerate(data(ds)):
        d,t,db=z['did'],z['tid'],z['db']
        if not y['labels']['witness']['ts']:continue
        s=y['sql']['witness'];slots=y['coverage']['witness']
        for a,v in jobs[ds,i]:
            if s not in v or not any(s==c['sql'] and slots[k] for k,c in enumerate(z['cands'][:6])):continue
            for k,c in enumerate(z['cands'][:6]):
                u=c['sql']
                if slots[k] or u not in v or v[s]==v[u]:continue
                def out(s):return sorted(map(str,con(ds,db).execute(s).fetchall()))
                try:
                    if out(s)!=out(u):continue
                except:continue
                xs.append((d,t,db,[m['key'] for m in repaired if m['did']==d],k,s,u))
    print(ds,len(xs),[a[:5] for a in xs if a[3]][:8], [a[:5] for a in xs[:4]])
    (H/f'check_{ds}.json').write_text(json.dumps(xs))
