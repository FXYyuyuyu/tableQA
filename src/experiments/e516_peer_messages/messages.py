from collections import defaultdict,Counter
from functools import lru_cache
import hashlib,pickle,re,sys,sqlite3,time,subprocess
from common516 import X,HERE,save,read
import sqlglot
from sqlglot import exp

def groups(ids,keys=range(7)):
    gr=defaultdict(list)
    for k in keys:
        if ids[k] is not None:gr[ids[k]].append(k)
    return sorted(gr.values(),key=lambda g:(-len(g),g[0]))
def donor(ids):
    gs=groups(ids,range(1,7))
    return gs[0] if gs and ids[0]!=ids[gs[0][0]] else []
def calibration(ds):
    train=read(next(X.glob(f'e498*/features_train_{ds}.json')))
    cal=defaultdict(lambda:[0,0,0])
    for r,nxt in zip(train,train[1:]):
        if nxt['tid']==0:continue
        assert r['did']==nxt['did']
        ids=[None]*7
        for i,g in enumerate(r['g']):
            for k in g['slots']:ids[k]=i
        g=donor(ids)
        if g:
            d=g[0];k=(len(g),not r['g'][ids[d]]['empty']);b=cal[k];b[0]+=1;b[1]+=r['flags'][d];b[2]+=r['flags'][0]
    return cal
@lru_cache(None)
def physical(sql):
    try:
        tree=sqlglot.parse_one(sql,read='sqlite')
        if not isinstance(tree,exp.Select) or tree.find(exp.CTE):return {}
        fr=tree.args.get('from_') or tree.args.get('from')
        if fr is None:return {}
        ts=[fr.this]+[j.this for j in tree.args.get('joins',[])]
        if not all(isinstance(t,exp.Table) for t in ts):return {}
        aliases={t.alias_or_name.lower():t.name.lower() for t in ts}
        out={}
        if any(x.is_star for x in tree.expressions):return {}
        for i,col in enumerate(x.unalias() for x in tree.expressions):
            if not isinstance(col,exp.Column):continue
            tb=aliases.get(col.table.lower()) if col.table else ts[0].name.lower() if len(ts)==1 else None
            if tb:out[tb+'.'+col.name.lower()]=i
        return out
    except Exception:return {}
def evidence(prior,opts):
    fields=[physical(s) for s,_ in [prior,*opts]];votes=set()
    for key in set(fields[0])&set(fields[1])&set(fields[2]):
        values=[]
        for f,(_,info) in zip(fields,[prior,*opts]):
            if not info or not info['n'] or f[key]>=info['ncol']:break
            values.append({row[f[key]] for row in info['sig'][0]})
        if len(values)!=3:continue
        inside=[v<=values[0] for v in values[1:]]
        if inside[0]!=inside[1]:votes.add(inside.index(True))
    return votes.pop() if len(votes)==1 else None
def fmt(info):
    if not info:return dict(status='unavailable',columns=[],rows=[],count=None)
    return dict(status='executed',columns=info['cols'],rows=[list(r) for r in info['sig'][0][:3]],count=info['n'])
def main():
    caches={};labels={}
    for pat in ('e396*/history/work_cache.pkl','e473*/evaluation_q4b/work_cache.pkl'):
        x=pickle.load(open(next(X.glob(pat)),'rb'))
        labels.update({k[1]:v['value']['ts'] for k,v in x.items() if k[0]=='label' and not v['error']})
        caches.update({k[1]:v['value'] for k,v in x.items() if k[0]=='execute' and not v['error']})
    for ds in ('sparc','cosql'):
        rows=read(HERE/f'pools_{ds}.json')
        flags=read(next(X.glob(f'e429*/paired_{ds}.json')))
        small=read(next(X.glob(f'e473*/q4b_paired_{ds}.json')))
        fs=read(next(X.glob(f'e498*/features_dev_{ds}.json')))
        missing={(ds,s or 'SELECT *',r['gold'],r['db']) for r in rows for a in ('independent','shared_all','q4b') for s in r[a]}-labels.keys()
        if missing:
            path=HERE/f'labels_{ds}.json';save(path,[('dev',d,db,s,g) for d,s,g,db in sorted(missing)])
            subprocess.run([sys.executable,str(next(X.glob('e498*/grade_six.py'))),str(path)],check=True)
            labels.update({(d,s,g,db):y['ts'] for (_,d,db,s,g),y in read(path.with_suffix('.labels'))})
        cal=calibration(ds);out=[];panel=[];diff=Counter()
        for mode in ('independent','shared_all','q4b'):
            for i,(r,s,h,f) in enumerate(zip(rows,small,flags,fs)):
                t=r['tid'];db=r['db'];ss=r[mode];keys=[(sql,db) for sql in ss]
                for sql,dbname in keys:
                    if not sql or (sql,dbname) in caches:continue
                    path=X.parents[1]/'data'/ds/'database'/dbname/(dbname+'.sqlite')
                    con=sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)
                    try:
                        end=time.monotonic()+3;con.set_progress_handler(lambda:int(time.monotonic()>end),1000)
                        cur=con.execute(sql);cols=tuple(z[0].lower() for z in cur.description)
                        vals=tuple(sorted(tuple('' if v is None else str(v) for v in rr) for rr in cur.fetchmany(20000)))
                        caches[sql,dbname]=dict(sig=(vals,len(cols)) if vals else ((),cols),cols=cols,n=len(vals),ncol=len(cols))
                    except sqlite3.Error:caches[sql,dbname]=None
                    finally:con.close()
                infos=[caches.get(k) for k in keys];ids=[v['sig'] if v else None for v in infos];gs=groups(ids)
                grades=s['arms']['q4b']['slots'] if mode=='q4b' else h['arms']['independent' if mode=='independent' else 'shared']['slots']
                actual=[bool(labels[ds,sql or 'SELECT *',r['gold'],db]) for sql in ss]
                diff[mode]+=sum(a!=b for a,b in zip(actual,grades));grades=actual
                assert all((x['did'],x['tid'],x['db'])==(r['did'],t,db) for x in (s,h,f))
                g=donor(prev_ids) if t else []
                row=dict(i=i,mode=mode,did=r['did'],tid=t,db=db,groups=gs,flags=grades,miss=f['miss'],base=bool(gs and grades[gs[0][0]]))
                row.update(private=row['base'],peer=row['base'])
                if g:
                    d=g[0];n,yp,ys=cal[len(g),bool(prev_info[d]['n'])]
                    p=(yp+1)/(n+2);p0=(ys+1)/(n+2)
                    row.update(donor=d,n=len(g),prob=p,self_prob=p0,donor_ok=bool(prev_grade[d]),self_ok=bool(prev_grade[0]),train_n=n)
                    gate=prev_info[d]['n']>0 and len(g)>=3 and n>=10 and p>=.65 and p>p0 and len(gs)>=2 and len(gs[0])-len(gs[1])<=1
                    if gate:
                        picks=[v[0] for v in gs[:2]]
                        opts=[(ss[k],infos[k]) for k in picks]
                        row['gate']=True;row['ref']=f['ref'];row['choice_flags']=[bool(grades[k]) for k in picks]
                        for a,j in [('peer',d),('private',0)]:
                            vote=evidence((prev_ss[j],prev_info[j]),opts) if f['ref'] else None
                            row[a+'_signal']=vote;row[a]=bool(grades[picks[vote if vote is not None else 0]])
                        if mode=='q4b':
                            panel.append(dict(i=i,did=r['did'],tid=t,ref=f['ref'],questions=[z['q'].rsplit('|',1)[-1] for z in rows[i-t:i+1]],choices=[ss[k] for k in picks],messages=dict(blind=None,private=fmt(prev_info[0]),peer=fmt(prev_info[d]))))
                out.append(row)
                prev_ids,prev_info,prev_ss,prev_grade=ids,infos,ss,grades
        panel.sort(key=lambda x:(not x['ref'],hashlib.sha256(f"e516 {ds} {x['i']}".encode()).digest()))
        keep=[];seen=set()
        for r in panel:
            if r['did'] not in seen:keep.append(r);seen.add(r['did'])
            if len(keep)>=16:break
        save(HERE/f'calibration_{ds}.json',{str(k):v for k,v in cal.items()})
        save(HERE/f'replay_{ds}.json',out)
        temp=HERE/f'prompts_{ds}.tmp';save(temp,keep);temp.replace(HERE/f'prompts_{ds}.json')
        print(ds,len(panel),len(keep),dict(diff),flush=True)
if __name__=='__main__':main()
