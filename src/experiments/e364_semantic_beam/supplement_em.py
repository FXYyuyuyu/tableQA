"""Supplement all complete train arms with auxiliary official EM; gates stay fixed."""
import copy,json,pickle,signal,sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]


def em_worker(job):
    def expired(*_):raise TimeoutError('EM task180s timeout')
    signal.signal(signal.SIGALRM,expired);signal.alarm(180)
    try:
        import anatomy as A
        from eval.evaluation import Evaluator
        sql,gold,db=job
        try:answer=bool(Evaluator().eval_exact_match(A.parsed(sql,db),A.parsed(gold,db))) if sql else False
        except (AssertionError,KeyError,ValueError,IndexError,TypeError):answer=False
        return job,dict(value=answer,error=None)
    except Exception as exc:return job,dict(value=None,error=repr(exc))
    finally:signal.alarm(0)


def supplement(report,progress=None):
    sys.path[:0]=[str(R),str(R/'src'),str(R/'src/experiments/e350_normalized_history')]
    import evaluate as E
    nses=E.load_frozen()
    with (H/'candidate_cache.pkl').open('rb') as f:cache=pickle.load(f)
    descriptions=[];jobs=set()
    for ds,ns in nses.items():
        table=ns['BASE'];S=ns['S']
        trace={(str(d['did']),int(t['tid'])):t for d in map(json.loads,(H/f'dialogs_{ds}.jsonl').read_text().splitlines()) for t in d['turns']}
        new={}
        for mode in ['control','semantic']:
            for track in ['A','B']:
                values=[]
                for t in table:
                    raw=trace[(str(t['did']),int(t['tid']))]['arms'][mode]['tracks'][track]['sql'];p=cache[(ds,raw,t['gold'],t['db'])]['value']
                    for sql,execution in p['executions'].items():S._E[(t['db'],sql)]=execution
                    values.append(dict(sql=p['sql'],raw=raw,r4=p['r4'],normal=p['labels'][p['sql']]['normal'],extended=p['labels'][p['sql']]['extended']))
                new[mode+'_'+track]=values
        protocols=report['datasets'][ds]
        def register(target,T,chosen,expected_ts=None):
            if expected_ts is not None:
                measured=E.metrics(T,[bool(c['ok']) for c in chosen])
                assert abs(measured['qm']-expected_ts['qm'])<1e-8 and abs(measured['im']-expected_ts['im'])<1e-8,'Auxiliary EM replay changed TS selections'
            keys=[(c['sql'],t['gold'],t['db']) for t,c in zip(T,chosen)]
            descriptions.append((target,[dict(did=t['did']) for t in T],keys));jobs.update(keys)
        for protocol,out in protocols.items():
            T=copy.deepcopy(table)
            # Selection never uses correctness labels. Normal labels suffice to
            # reproduce the same SQL identities; extended labels affect TS only.
            S.set_ctx(T);chosen=[S.select(t,prune=False,use_route=False) for t in T]
            register(out['baseline'],T,chosen,out['baseline']['ts'] if protocol=='normal' else None)
            for name,cs in new.items():
                register(out['chains'][name],T,cs)
                trial=copy.deepcopy(T)
                for t,c in zip(trial,cs):t['cands'].append(dict(c,slot=7,ok=c[protocol]['ts']))
                S.set_ctx(trial);chosen=[S.select(t,prune=False,use_route=False) for t in trial]
                register(out['single_add8'][name],trial,chosen,out['single_add8'][name]['ts'] if protocol=='normal' else None)
            def pair(position,mode=None,slots=None):
                trial=copy.deepcopy(T)
                for i,t in enumerate(trial):
                    a,b=([dict(t['cands'][k]) for k in slots] if slots else [dict(new[mode+'_'+track][i],ok=new[mode+'_'+track][i][protocol]['ts']) for track in ['A','B']])
                    if position=='append2':t['cands'] += [dict(a,slot=7),dict(b,slot=8)]
                    else:t['cands'][2]=dict(a,slot=2);t['cands'].append(dict(b,slot=7))
                S.set_ctx(trial);return trial,[S.select(t,prune=False,use_route=False) for t in trial]
            for position in ['append2','replace2_add8']:
                for mode in ['control','semantic']:
                    target=out['pools'][mode+'_'+position]['metrics'];trial,chosen=pair(position,mode)
                    register(target,trial,chosen,target['ts'] if protocol=='normal' else None)
                for entry in out['copies'][position]:
                    trial,chosen=pair(position,slots=entry['slots']);register(entry['metrics'],trial,chosen,entry['metrics']['ts'] if protocol=='normal' else None)
    p=H/'em_cache.pkl'
    cache=pickle.loads(p.read_bytes()) if p.exists() else {}
    def status():
        if progress:progress(dict(state='supplementing_auxiliary_em',complete_em_labels=sum(k in cache for k in jobs),total_em_labels=len(jobs),unknown_em=sum(bool(v['error']) for v in cache.values()),note='All-arm auxiliary EM; TS/EX gates unchanged'))
    status()
    with ProcessPoolExecutor(8,initializer=E.B.init_worker) as pool:
        for n,(key,result) in enumerate(pool.map(em_worker,sorted(jobs-cache.keys()),chunksize=1),1):
            cache[key]=result
            if n%100==0:E.save_cache(p,cache);status()
    E.save_cache(p,cache)
    status()
    if any(cache[key]['error'] for key in jobs):raise RuntimeError('Unknown auxiliary EM; no complete six-metric report')
    for target,T,keys in descriptions:target['em']=E.metrics(T,[cache[key]['value'] for key in keys])
    for protocols in report['datasets'].values():
        for out in protocols.values():
            base=out['baseline']['em']
            for entry in list(out['pools'].values())+[c for v in out['copies'].values() for c in v]+[dict(metrics=v) for v in out['single_add8'].values()]:
                m=entry['metrics']['em'];m.update(delta_qm=m['qm']-base['qm'],delta_im=m['im']-base['im'])
    report['auxiliary_em']=dict(complete=True,unique_tasks=len(jobs),gates_unchanged=True,definition='Official parsed exact match on the same prepared SQL; all arms, no selection-after W/H1b')
    (H/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    return report
