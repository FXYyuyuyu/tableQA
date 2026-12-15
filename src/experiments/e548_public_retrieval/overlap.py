from verify import H,read
from collections import Counter
for root in [H,H.parent/'e548b_public_context']:
 n=int((root/'verified').read_text())
 for ds in ('sparc','cosql'):
    audit=read(H/f'audit_{ds}.json')
    calls=read(root/f'calls{n}_{ds}.json')
    for a in ['minimal','witness']:
        def overlap(k,ids):return len(set(ids)&set(audit[k]['old']))
        p=sum(overlap(k,row[a]['original']) for k,row in calls.items())
        q=sum(overlap(k,row[a]['selected']) for k,row in calls.items())
        print(root.name,ds,a,p,q,4*len(calls))
