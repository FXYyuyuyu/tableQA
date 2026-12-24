from devrows import *
import itertools
rows=list(csv.DictReader((H/'turns.csv').open()))
ans=[]
for ds in ['sparc','cosql']:
    by=[list(g) for d,g in itertools.groupby((r for r in rows if r['ds']==ds),key=lambda r:r['did'])]
    for group in ['length4+','shared-correct-prefix']:
        for t in range(4):
            turns=[g[t] for g in by if (len(g)>=4 if group=='length4+' else (len(g)>t and all(all(int(r[k]) for k in ['base','select6','press']) for r in g[:t])))]
            ans.append(dict(ds=ds,cohort=group,t=t+1,N=len(turns),**{k:round(100*sum(int(r[k]) for r in turns)/len(turns),2) for k in ['base','select6','press']}))
save('prefix',ans)
