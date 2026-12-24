"""Counterfactual P7 direct submission with roll-forward using the frozen e548b retriever."""
from pathlib import Path
import sys,os,json,pickle,subprocess
H=Path(__file__).resolve().parent
E=H.parent
A=E/'e548b_public_context'
exec((H/'prepare.py').read_text().split('for ds in (')[0])
from uncast import uncast
from common479 import execute,read
sys.path.insert(0,str(E/'e429_final_system'))
from replay import predictions,submit,scoring
from concurrent.futures import ThreadPoolExecutor
rw={}
exec((E/'e316_paper_runs/em_rewrite_abl.py').read_text().split('split = sys.argv[1]')[0],rw)
from h1_rule import rewrite
def normalize(s,r):
    s=rewrite(s,r['q'],True) or s
    s=rw['rewrite'](s,r['db']) or s
    return rewrite(s,r['q'],True) or s

def regenerate(ds):
    subprocess.run([sys.executable,'-u',str(H/'generate.py'),ds,'2'],check=True)
choose=os.environ.get('CHOOSE')=='1'
D=H/'choose' if choose else H
D.mkdir(exist_ok=True)
jobs=[]
for ds in ('sparc','cosql'):
    rows=read(E/f'e273_select_train/cache_dev_e335ng_{ds[0]}.json')
    S.set_ctx(rows)
    formal,r4=pickle.loads((H/f'{ds}.pkl').read_bytes())
    ref=read(A/'eval3'/f'paired_dev_{ds}.json')
    six=predictions(A/'eval3'/f'pred_{ds}_six.sql',rows)
    vote=predictions(A/'eval3'/f'pred_{ds}_witness.sql',rows)
    sites=read(E/'e546_public_p7'/f'plan_dev_{ds}.json')
    calls=read(A/f'calls3_{ds}.json')
    for n in range(7):
        changed=[];results=[];prefix={}
        for i,(r,base) in enumerate(zip(rows,ref)):
            d,t,db=r['did'],r['tid'],r['db']
            key=f'{d}.{t}'
            assert (d,t,db)==tuple(base[k] for k in ('did','tid','db'))
            if t==0:states=dict(six=None,vote=None,direct=None)
            path=ROOT/'data'/ds/'database'/db/(db+'.sqlite')
            cur=dict(did=d,tid=t,db=db,trigger=key in calls)
            candidate=six[i]
            if key in calls:
                item=calls[key]['witness']
                if item['previous']!=prefix[f'{d}.{t-1}']['witness']:changed.append(key)
                raw=item['sql'] or ''
                rep=S.rep(raw,db)
                sql=uncast(r4.get((rep,db),rep)) if raw!=r['cands'][6]['raw'] else formal[i]['cands'][6]['sql']
                status,sig,_=execute(ds,db,sql)
                cur['status']=status
                if status in ('ok','empty'):
                    candidate=normalize(sql,r)
                    opts=sites[d]['sites'][str(t)]['options']
                    cur['matches']= [j for j,s in enumerate(opts) if execute(ds,db,s)[1]==sig]
                if choose:
                    candidate=six[i]
                    if len(cur.get('matches',[]))==1:
                        choice=opts[cur['matches'][0]]
                        slot=[c['sql'] for c in r['cands'][:6]].index(choice)
                        target=formal[i]['cands'][slot]['sql']
                        if execute(ds,db,target)[1]==sig:
                            candidate=normalize(target,r)
                            cur['chosen_slot']=slot
                cur['p7']=sql
            for a,s in [('six',six[i]),('vote',vote[i]),('direct',candidate)]:
                out,states[a],_=submit(r['q'],s,path,states[a])
                cur[a]=out
                if a!='direct':assert out==base['sql']['six' if a=='six' else 'witness']
            prefix[key]={'witness':cur['direct']}
            results.append(cur)
        print('stale',ds,n,changed,flush=True)
        (D/f'rows_{ds}_{n}.json').write_text(json.dumps(results))
        if n==0 or not changed:jobs.append((ds,n,rows,ref,results))
        if not changed:break
        (D/f'prior_{ds}.json').write_text(json.dumps(prefix))
        (D/f'cache_{ds}.json').write_text(json.dumps(calls))
        regenerate(ds)
        calls=read(D/f'new_{ds}.json')
    else:raise RuntimeError('unstable prefix')
    (D/f'final_{ds}.json').write_text(json.dumps(calls))
for ds,n,rows,ref,results in jobs:
    for r,b,o in zip(rows,ref,results):
        o['ts']={'six':b['labels']['six']['ts'],'vote':b['labels']['witness']['ts']}
        o['ts']['direct']=next((o['ts'][a] for a in ['six','vote'] if o['direct']==o[a]),None)
        if o['ts']['direct'] is None:
            o['ts']['direct']=scoring.label('dev',ds,r['db'],o['direct'],r['gold'])['ts']
    (D/f'scored_{ds}_{n}.json').write_text(json.dumps(results))
    print('scored',ds,n,flush=True)
