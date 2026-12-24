from devrows import *
import sys
A=E/'e548b_public_context'
exec((A/'eval3/expanded_evaluator.txt').read_text().split('def main():')[0])
sys.path.insert(0,str(E/'e350_normalized_history'))
import sel as S
from uncast import uncast
spec=importlib.util.spec_from_file_location('contract_selector',E/'e357_contract_select/selector.py')
cm=importlib.util.module_from_spec(spec);spec.loader.exec_module(cm)
times=[];details=[]
for ds in ['sparc','cosql']:
    formal,r4=pickle.loads((E/'e553_direct'/f'{ds}.pkl').read_bytes())
    calls=read(A/f'calls3_{ds}.json')
    rows=[v[2] for v in data(ds)]
    S.set_ctx(rows);S.set_ctx(formal)
    ps,cs=cm.Selector(S),cm.Selector(S)
    for i,(r,f) in enumerate(zip(rows,formal)):
        db=r['db'];key=r['did']+'.'+str(r['tid'])
        raw=[c['raw'] for c in r['cands'][:6]]
        if key in calls:raw.append(calls[key]['witness']['sql'] or '')
        start=time.perf_counter()
        a=[];b=[];seen={}
        for k,s in enumerate(raw):
            if s not in seen:
                rep=S.rep(s,db);ext,hit=S.E4.r4_repair(rep,db) if rep else (rep,False)
                seen[s]=(dict(raw=s,sql=uncast(ext if hit else rep),r4=bool(hit)),dict(raw=rep,sql=uncast(r4.get((rep,db),rep)),r4=(rep,db) in r4))
            ac,bc=seen[s]
            a.append(dict(ac,slot=k));b.append(dict(bc,slot=k))
        delta=time.perf_counter()-start
        n=sum(c['sql']!=t['sql'] for cs0,ts in [(a,r['cands']),(b,f['cands'])] for c,t in zip(cs0[:6],ts))
        a[:6]=r['cands'][:6];b[:6]=f['cands'][:6]
        start=time.perf_counter()
        @lru_cache(None)
        def execute(s,db):
            if not s:return None
            out=pool_job(('execute',(s,db)))[1]
            assert not out['error'],out
            return out['value']
        S.exq=execute
        info={};ch=ps.choose(dict(r,cands=a),info=info);core=cs.choose(dict(f,cands=b))
        mem=[a[k] for k in info['groups'][info['win']]] if 'win' in info else []
        sqls=sorted({m['sql'] for m in mem})
        first=time.perf_counter()-start
        start=time.perf_counter()
        if len(sqls)>1:
            out=pool_job(('robust',(key,i,db,tuple(sqls),tuple(c['sql'] for c in a if c['sql']))))[1]
            assert not out['error'],out
            sig=out['value']
            filtered=[m for m in mem if sig[m['sql']]==sig.get(ch['sql'],())]
            details.append(dict(ds=ds,key=key,db=db,ch=ch['sql'],core=core['sql'],mem=mem,retain=[m['slot'] for m in filtered],different={str(m['slot']):[k for k,(x,y) in enumerate(zip(sig[m['sql']],sig.get(ch['sql'],()))) if x!=y and x is not None and y is not None] for m in mem}))
            for u in filtered:
                for v in filtered:
                    if u['sql']<v['sql']:pool_job(('pair',(u['sql'],v['sql'],db)))
        end=time.perf_counter()-start
        times.append(dict(ds=ds,key=key,repair=delta,execute_select=first,verify=end,changed=n))
        if i%100==0:print(ds,i)
    (H/'probes.json').write_text(json.dumps(details))
    save('timing',times)
