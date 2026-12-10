#!/usr/bin/env python3
"""One bounded process pool; complete frozen train comparison for count encoding."""
import json
import os
import resource
import signal
import sys
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
os.chdir(ROOT)
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NP='8')
from encoding import rewrite


def worker_init():
    # Bound extra virtual memory beyond the inherited imports (shared pages).
    vms=int(next(l.split()[1] for l in Path('/proc/self/status').read_text().splitlines() if l.startswith('VmSize:')))*1024
    resource.setrlimit(resource.RLIMIT_AS,(vms+512*1024**2,vms+512*1024**2))


def judge(job):
    old,new,gold,db,ds=job
    import tsjudge as tj
    from eval.exec_eval import postprocess
    def expired(*_):raise TimeoutError('60-second hard task timeout')
    signal.signal(signal.SIGALRM,expired);signal.alarm(60)
    try:
        orig=ROOT/'data/sparc/database'/db/f'{db}.sqlite'
        a=tj.run(str(orig),postprocess(old));b=tj.run(str(orig),postprocess(new))
        if a is not None and a!=b:raise ValueError('Encoding changed original SQL result')
        tj.SUITE=str(ROOT/'src/experiments/e278_train_testsuite/suite_train')
        before=tj.judge((old,gold,db))[1][1]
        after=tj.judge((new,gold,db))[1][1]
        extended=after
        if ds=='cosql' and (ROOT/'src/experiments/e341_grain_audit/suite_cosql_extra_v1'/db).exists() and after:
            tj.SUITE=str(ROOT/'src/experiments/e341_grain_audit/suite_cosql_extra_v1')
            extended=tj.judge((new,gold,db))[1][1]
        return job,dict(before=bool(before),after=bool(after),extended_after=bool(extended),raw_equivalent=a is not None,error=None)
    except Exception as exc:return job,dict(error=str(exc))
    finally:signal.alarm(0)


def load(ds):
    sys.argv=['x',ds,'train']
    ns={'__name__':'frozen_selector'}
    src=(ROOT/'src/experiments/e339_diverse_prompts/div_eval.py').read_text().split('for nm in names:')[0]
    exec(compile(src,'frozen_div_eval','exec'),ns)
    return ns


def main():
    status=dict(state='preparing')
    def save(): (HERE/'status.json').write_text(json.dumps(status,indent=2))
    save()
    contexts={ds:load(ds) for ds in ('sparc','cosql')}
    jobs=set();maps={}
    for ds,ns in contexts.items():
        changes={}
        for i,t in enumerate(ns['BASE']):
            for k,c in enumerate(t['cands']):
                new=rewrite(c['sql'])
                if new:
                    j=(c['sql'],new,t['gold'],t['db'],ds);jobs.add(j);changes[(i,k)]=j
        maps[ds]=changes
        print('SCOPE',ds,'candidate_triggers',len(changes),'turns',len({i for i,k in changes}),flush=True)
    cache_path=HERE/'labels.json'
    cache=json.loads(cache_path.read_text()) if cache_path.exists() else {}
    missing=sorted(j for j in jobs if '\x1f'.join(j) not in cache)
    status.update(state='labeling',jobs=len(jobs),missing=len(missing));save()
    with ProcessPoolExecutor(8,initializer=worker_init) as pool:
        for n,(j,v) in enumerate(pool.map(judge,missing,chunksize=1),1):
            cache['\x1f'.join(j)]=v
            if n%25==0:status['completed_jobs']=n;save()
    cache_path.write_text(json.dumps(cache,ensure_ascii=False,indent=2))
    status['completed_jobs']=len(missing)
    if any(cache['\x1f'.join(j)]['error'] for j in jobs):
        status.update(state='failed',reason='equivalence or evaluation error; inspect labels.json');save()
        raise RuntimeError(status['reason'])
    extra_path=ROOT/'src/experiments/e341_grain_audit/labels_extra_cosql.json'
    extra=json.loads(extra_path.read_text()) if extra_path.exists() else {}
    report=dict(metric='frozen train synthetic TS; diagnostic extension separately',datasets={})
    events=[]
    for ds,ns in contexts.items():
        base=ns['BASE'];changes=maps[ds]
        count=Counter()
        def altered(i,k,extended=False):
            c=base[i]['cands'][k]
            job=changes.get((i,k))
            if not job:return dict(c,ok=old_ok(c,base[i],extended))
            lab=cache['\x1f'.join(job)]
            if bool(c['ok'])!=lab['before']:raise RuntimeError('Frozen cache and fresh original labels disagree')
            return dict(c,raw=job[1],sql=job[1],ok=lab['extended_after'] if extended else lab['after'])
        def old_ok(c,t,extended):
            if not extended or ds!='cosql' or not c['ok']:return bool(c['ok'])
            key='\x1f'.join((c['sql'],t['gold'],t['db']))
            if not (ROOT/'src/experiments/e341_grain_audit/suite_cosql_extra_v1'/t['db']).exists():return bool(c['ok'])
            if key not in extra or extra[key]['error']:raise RuntimeError('Missing supplemental baseline label')
            return bool(extra[key]['ok'])
        for (i,k),job in changes.items():
            lab=cache['\x1f'.join(job)];old=base[i]['cands'][k]
            count['triggers']+=1;count['candidate_wins']+=lab['after'] and not old['ok'];count['candidate_losses']+=old['ok'] and not lab['after']
        item=dict(counts=count,protocols={})
        for ext in (False,True) if ds=='cosql' else (False,):
            bpool=ns['S'].set_ctx([dict(t,cands=[dict(c,ok=old_ok(c,t,ext)) for c in t['cands']]) for t in base])
            bw,bq,bi,_=ns['score'](bpool)
            def dflags(flags):
                d=defaultdict(list)
                for t,f in zip(base,flags):d[t['did']].append(bool(f))
                return {did:all(fs) for did,fs in d.items()}
            bd=dflags([w['ok'] for w in bw])
            modes={}
            for scope in ('all7','P3_only','final_only'):
                if scope=='final_only':
                    aw=[]
                    for i,(t,w) in enumerate(zip(base,bw)):
                        k=next(k for k,c in enumerate(t['cands']) if c['sql']==w['sql'])
                        aw.append(altered(i,k,ext))
                    aq=100*sum(w['ok'] for w in aw)/len(aw)
                    ad=dflags([w['ok'] for w in aw]);ai=100*sum(ad.values())/len(ad)
                else:
                    pool=ns['S'].set_ctx([dict(t,cands=[altered(i,k,ext) if scope=='all7' or k==3 else dict(c,ok=old_ok(c,t,ext)) for k,c in enumerate(t['cands'])]) for i,t in enumerate(base)])
                    aw,aq,ai,_=ns['score'](pool);ad=dflags([w['ok'] for w in aw])
                perdb=defaultdict(lambda:Counter(turn_wins=0,turn_losses=0,dialogue_wins=0,dialogue_losses=0))
                db_by_did={t['did']:t['db'] for t in base}
                for i,(t,b,a) in enumerate(zip(base,bw,aw)):
                    perdb[t['db']]['turn_wins']+=a['ok'] and not b['ok'];perdb[t['db']]['turn_losses']+=b['ok'] and not a['ok']
                    if a['ok']!=b['ok']:
                        events.append(dict(dataset=ds,extended=ext,scope=scope,did=t['did'],tid=t['tid'],db=t['db'],q=t['q'],gold=t['gold'],before=b['sql'],after=a['sql'],before_ok=b['ok'],after_ok=a['ok']))
                for d in bd:
                    perdb[db_by_did[d]]['dialogue_wins']+=ad[d] and not bd[d];perdb[db_by_did[d]]['dialogue_losses']+=bd[d] and not ad[d]
                modes[scope]=dict(qm=aq,im=ai,delta_qm=aq-bq,delta_im=ai-bi,
                    turn_wins=sum(a['ok'] and not b['ok'] for b,a in zip(bw,aw)),turn_losses=sum(b['ok'] and not a['ok'] for b,a in zip(bw,aw)),
                    dialogue_wins=sum(ad[d] and not bd[d] for d in bd),dialogue_losses=sum(bd[d] and not ad[d] for d in bd),by_database=dict(perdb))
                print('RESULT',ds,'extra' if ext else 'frozen',scope,round(aq-bq,3),round(ai-bi,3),flush=True)
            item['protocols']['extended' if ext else 'frozen']=dict(baseline=dict(qm=bq,im=bi),modes=modes)
        report['datasets'][ds]=item
    gates={}
    for scope in ('all7','final_only'):
        ms=[d['protocols']['frozen']['modes'][scope] for d in report['datasets'].values()]
        gates[scope]=all(m['delta_qm']>=-1e-8 and m['delta_im']>=-1e-8 for m in ms) and any(m['delta_im']>1e-8 for m in ms)
    report['train_gate']=gates
    (HERE/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    (HERE/'events.jsonl').write_text(''.join(json.dumps(e,ensure_ascii=False)+'\n' for e in events))
    status.update(state='complete',train_gate=gates);save()
    print('GATE',gates,flush=True)


if __name__=='__main__':main()
