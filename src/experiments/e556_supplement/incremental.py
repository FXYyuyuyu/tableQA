"""Re-evaluate only dialogs touched by PAC. Validate unmodified arm including guard against all official six outputs in those dialogs."""
from devrows import *
import sys
step=int(sys.argv[2])
A=E/'e548b_public_context'
exec((A/'eval3/expanded_evaluator.txt').read_text().split('def main():')[0])
sys.path.insert(0,str(E/'e350_normalized_history'))
import sel as S
from uncast import uncast
spec=importlib.util.spec_from_file_location('contract_selector',E/'e357_contract_select/selector.py')
cm=importlib.util.module_from_spec(spec);spec.loader.exec_module(cm)
sys.path.insert(0,str(E/'e475_five_row_ablation'))
from replay_ablation import normalize,apply_exclusion,official_evaluator
import gen as G
base=H/'qall_0';dest=H/f'qllama_{step}'
dest.mkdir(exist_ok=True)
cache=pickle.loads((base/'work_cache.pkl').read_bytes())
def job(k,a):
    if (k,a) not in cache:
        cache[k,a]=pool_job((k,a))[1]
    assert not cache[k,a]['error']
    return cache[k,a]['value']
S.exq=lambda s,db:job('execute',(s,db)) if s else None
def choose(i,t,f,ps,cs):
    db=t['db']
    ps.index=cs.index=i
    info={}
    ch=ps.choose(t,info=info);s=cs.choose(f)['sql'] or 'SELECT *'
    mem=[t['cands'][k] for k in info['groups'][info['win']]] if 'win' in info else []
    sqls=tuple(sorted(set(c['sql'] for c in mem)))
    if len(sqls)>1 and s==ch['sql']:
        allsql=tuple(c['sql'] for c in t['cands'] if c['sql'])
        sig=job('robust',('local',i,db,sqls,allsql))
        classes=[]
        for m in mem:
            if sig.get(m['sql'])!=sig.get(ch['sql']):continue
            for group in classes:
                a,b=sorted((m['sql'],group[0]['sql']))
                if a==b or job('pair',(a,b,db)):group.append(m);break
            else:classes.append([m])
        cur=next((c for c in classes if any(m['sql']==s for m in c)),None)
        if cur is not None:
            best=max(classes,key=lambda c:(len(c),c is cur))
            if len(best)>len(cur):s=S.stage2(best,db,ctx=t.get('ctx'))['sql']
    return normalize(s,t['q'],db)
bad=[]
for ds in ['sparc','cosql']:
    calls=read(H/f'sites_llama_{ds}.json') if not step else read(H/f'calls_llama_{step}_{ds}.json')
    assert calls.keys()==read(H/f'sites_llama_{ds}.json').keys()
    affected={k.split('.')[0] for k in calls}
    formal,r4=pickle.loads((E/'e553_direct'/f'{ds}.pkl').read_bytes())
    rows=[z for _,_,z in data(ds)]
    proxy,core=pickle.loads((H/f'private_llama_{ds}.pkl').read_bytes())
    S.set_ctx(proxy);S.set_ctx(core)
    result=read(base/f'paired_dev_{ds}.json')
    if step>1:
        prev=read(H/f'calls_llama_{step-1}_{ds}.json')
        result=read(H/f'qllama_{step-1}'/f'paired_dev_{ds}.json')
        affected={k.split('.')[0] for k in calls if calls[k]['witness']['sql']!=prev[k]['witness']['sql']}
        for i,r in enumerate(result):
            key=r['did']+'.'+str(r['tid'])
            if key in calls and r['did'] not in affected:
                assert calls[key]['witness']['previous']==result[i-1]['sql']['publlama']
    for arm in (['sixllama','publlama'] if step else ['sixllama']):
        ps=cm.Selector(S);cs=cm.Selector(S)
        for i,(r,t,f,z) in enumerate(zip(result,proxy,core,rows)):
            d,j,db=r['did'],r['tid'],r['db']
            key=f'{d}.{j}'
            if d not in affected:continue
            if arm=='publlama':
                for field in ['sql','labels','coverage']:r[field][arm]=copy.deepcopy(r[field]['sixllama'])
            if not j:state=None
            if arm=='publlama' and key in calls:
                w=calls[key]['witness']
                if w['previous']!=result[i-1]['sql'][arm]:bad.append([ds,key])
                s=w['sql'] or ''
                if s==z['cands'][6]['raw']:a,b=z['cands'][6],formal[i]['cands'][6]
                else:
                    rep=S.rep(s,db);_,(p,hit)=S._prep_one((s,db))
                    a=dict(slot=6,raw=s,sql=p,r4=hit);b=dict(slot=6,raw=rep,sql=uncast(r4.get((rep,db),rep)),r4=(rep,db) in r4)
                t=dict(t,cands=t['cands']+[a]);f=dict(f,cands=f['cands']+[b])
                r['coverage'][arm].append(official_evaluator()('dev',ds,db,b['sql'] or 'SELECT *',z['gold'])['ts'])
            pred=choose(i,t,f,ps,cs)
            sql,state,_=apply_exclusion(z['q'],pred,path(ds,db),state)
            if arm=='sixllama':
                assert sql==r['sql'][arm],(ds,key,sql,r['sql'][arm])
            elif sql!=r['sql'][arm]:
                r['sql'][arm]=sql;r['labels'][arm]=official_evaluator()('dev',ds,db,sql,z['gold'])
        print(ds,arm,len(affected),flush=True)
    if step:
        touched={k.split('.')[0] for k in calls}
        for r in result:
            if r['did'] not in touched:
                for field in ['sql','labels','coverage']:r[field]['publlama']=copy.deepcopy(r[field]['sixllama'])
    (dest/f'paired_dev_{ds}.json').write_text(json.dumps(result))
print('stale',bad)
if step:(dest/'verified.json').write_text(json.dumps(bad))
