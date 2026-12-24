from devrows import *
from statistics import mean
from collections import defaultdict,Counter
from itertools import groupby
def table(name,values):
    print(name)
    for r in values:print(*r.values())
    if values:save(name,values)
def rates(lst):
    return [round(100*mean(v),2) for v in lst]
def rows(ds,arm,ids,q,cov):
    grouped=defaultdict(list)
    for d,v in zip(ids,q):grouped[d].append(v)
    im=[all(v) for v in grouped.values()]
    p=rates([q,im,[any(v) for v in cov]])
    return dict(ds=ds,method=arm,N=len(q),QM=p[0],IM=p[1],Cov=p[2],AvgSlot=round(mean([mean(v) for v in cov])*100,2),correct=sum(q),dialogs=sum(im),covered=sum(map(any,cov)))
hist=[];models=[];cost=[];err=[];cases=[]
for ds in ('sparc','cosql'):
    panel=list(data(ds));ids=[x['did'] for x,y,z in panel]
    rec=list(r for r in csv.DictReader((H/'turns.csv').open()) if r['ds']==ds)
    failures=[r for r in rec if r['error']]
    for typ in ['source/join','aggregation/order/set','scope','projection/other','unparsed','execution']:
        e=[r for r in failures if r['error']==typ]
        miss=sum(int(r['cov'])==0 for r in e)
        err.append(dict(ds=ds,signature=typ,N=len(e),pct=round(100*len(e)/len(failures),2),uncovered=miss,covered=len(e)-miss))
    for name in ('six','witness'):
        print(ds,name,sum(any(y['coverage'][name]) for x,y,z in panel))
    if (H/'qhistory_0/verified.json').exists():
        hs=read(H/'qhistory_0'/f'paired_dev_{ds}.json')
        assert ids==[x['did'] for x in hs]
        print(ds,Counter(v['reuse'] for p in (H/'shared'/ds).glob('*.json') for t in read(p) for v in t['chains']))
        for k in ['sixprivate','sixshared']:
            hist.append(rows(ds,k,ids,[x['labels'][k]['ts'] for x in hs],[x['coverage'][k] for x in hs]))
        print(ds,'history IM wins/losses',Counter(tuple(all(x['labels'][k]['ts'] for x in rr) for k in ['sixprivate','sixshared']) for rr in ([*g] for _,g in groupby(hs,key=lambda x:x['did']))))
    verified=[p.parent for p in H.glob('qllama_*/verified.json') if read(p)==[]]
    if verified:
        ll=read(sorted(verified)[-1]/f'paired_dev_{ds}.json');base=read(H/f'base_llama_{ds}.json')
        assert ids==[x['did'] for x in ll]==[x['did'] for x in base]
        models.append(rows(ds,'Base',ids,[x['ts'] for x in base],[[x['cov']] for x in base]))
        k='publlama'
        models.append(rows(ds,'PRESS-SQL',ids,[x['labels'][k]['ts'] for x in ll],[x['coverage'][k] for x in ll]))
    if (H/f'sc_{ds}.csv').exists():
        samples=list(csv.DictReader((H/f'sc_{ds}.csv').open()))
        assert len(samples)==6*len(ids)
        for m,n in [('Base',1),('SC@6',6)]:
            part=samples[:len(ids)*n]
            i,o=[sum(int(t[k]) for t in part)/len(ids) for k in ['prompt','output']]
            wall=mean(max(float(t['lat']) for t in part[j::len(ids)]) for j in range(len(ids)))
            cost.append(dict(ds=ds,arm=m,input=round(i,2),output=round(o,2),total=round(i+o,2),parallel_proxy_s=round(wall,3)))
    m=[r for r in csv.DictReader((H/'cost.csv').open()) if r['ds']==ds]
    for mod,keys in [('Six',['private']),('PRESS-SQL',['private','pac'])]:
        i,o=[mean(sum(float(r[k+'_'+suffix]) for k in keys) for r in m) for suffix in ['in','out']]
        cost.append(dict(ds=ds,arm=mod,input=round(i,2),output=round(o,2),total=round(i+o,2),parallel_proxy_s=round(mean(float(r['private_max_s'])+(float(r['pac_s']) if mod=='PRESS-SQL' else 0) for r in m),3)))
    if (H/'timing.csv').exists():
        tt=[r for r in csv.DictReader((H/'timing.csv').open()) if r['ds']==ds]
        if tt:print(ds,len(tt),'ms',*[round(mean(float(r[k]) for r in tt)*1000,2) for k in ('repair','execute_select','verify')],sum(int(r['changed']) for r in tt))
for n,v in [('errors',err),('history_results',hist),('llama_results',models),('efficiency',cost)]:table(n,v)
