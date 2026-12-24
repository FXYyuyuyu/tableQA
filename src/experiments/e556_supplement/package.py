from devrows import *
from zipfile import ZipFile,ZIP_DEFLATED
from itertools import groupby
from math import comb
evidence=[];pairs=[]
for ds in ('sparc','cosql'):
    history=read(H/f'qhistory_0/paired_dev_{ds}.json')
    verified=max(int(p.parent.name.split('_')[-1]) for p in H.glob('qllama_*/verified.json') if not read(p))
    llama=read(H/f'qllama_{verified}/paired_dev_{ds}.json')
    base=read(H/f'base_llama_{ds}.json')
    assert len(history)==len(llama)==len(base)==dict(sparc=1203,cosql=1007)[ds]
    for (x,y,z),a,b,c in zip(data(ds),history,llama,base):
        assert all(a[k]==b[k]==c[k]==z[k] for k in ['did','tid','db'])
        row=dict(ds=ds,did=z['did'],turn=z['tid']+1,db=z['db'],llama_base=int(c['ts']),llama_base_cov=int(c['cov']))
        for r,keys in [(a,('sixprivate','sixshared')),(b,('sixllama','publlama')),(y,('six','witness'))]:
            for k in keys:
                row[k]=int(r['labels'][k]['ts'])
                row[k+'_hits']=sum(r['coverage'][k])
                row[k+'_K']=len(r['coverage'][k])
        evidence.append(row)
    rows0=[r for r in evidence if r['ds']==ds]
    dialogs=[list(g) for _,g in groupby(rows0,key=lambda r:r['did'])]
    for l,r in [('six','witness'),('sixprivate','sixshared'),('llama_base','publlama'),('sixllama','publlama')]:
        for kind,sample in [('QM',[[x] for x in rows0]),('IM',dialogs)]:
            labels=[(all(t[l] for t in g),all(t[r] for t in g)) for g in sample]
            w=labels.count((False,True));loss=labels.count((True,False))
            p=min(1,2*sum(comb(w+loss,i) for i in range(min(w,loss)+1))/2**(w+loss))
            pairs.append(dict(dataset=ds,before=l,after=r,unit=kind,n=len(sample),wins=w,losses=loss,delta_pp=round((w-loss)*100/len(sample),3),two_sided_exact_IM=p if kind=='IM' else ''))
save('paired_labels',evidence);save('paired_effects',pairs)
files=['REPORT.md','README.md','CASES.md','cases.json','breakdown.pdf','breakdown.png','breakdown.tex']
files.extend(t+'.csv' for t in 'strata prefix history_results llama_results paired_effects errors efficiency cost timing turns paired_labels sc_cosql sc_sparc'.split())
with ZipFile(H/'PRESS-SQL-supplement.zip','w',ZIP_DEFLATED) as z:
    for f in files:z.write(H/f,f)
    for p in H.glob('*.py'):
        if p.name!='check.py':z.write(p,'scripts/'+p.name)
