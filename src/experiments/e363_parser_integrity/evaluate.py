#!/usr/bin/env python3
"""One bounded label pool; original candidate EX cached once for later experiments."""
import copy,json,os,pickle,signal,sys
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
H=Path(__file__).resolve().parent;R=H.parents[2]
os.chdir(R);sys.path[:0]=[str(R),str(R/'src'),str(R/'src/experiments/e350_normalized_history')]
import evaluate as E
from bounded_match import compare_pair
from mtsql.gen.sql_guard import clean_sql

def save(name,x):(H/name).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def worker(job):
    kind,arg=job
    if kind=='packet':
        _,result=E.job_worker(arg);return job,result
    ds,sql,gold,db=arg
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('EX label180s')));signal.alarm(180)
    try:
        p,g=E.normalize(sql),E.normalize(gold)
        ex=False if not p.strip() else bool(compare_pair(R/f'data/sparc/database/{db}/{db}.sqlite',p,g,'order by' in g.lower()))
        return job,dict(value=ex,error=None)
    except Exception as exc:return job,dict(value=None,error=repr(exc))
    finally:signal.alarm(0)

def main():
    save('evaluation_status.json',dict(state='preparing'))
    nses=E.load_frozen();rows=[json.loads(l) for l in (H/'candidates.jsonl').read_text().splitlines()]
    by={(x['dataset'],x['index'],x['slot']):x for x in rows}
    raw={};jobs=set()
    for ds,ns in nses.items():
        for i,t in enumerate(ns['BASE']):
            for k,c in enumerate(t['cands']):
                jobs.add(('ex',(ds,c['sql'],t['gold'],t['db'])))
                x=by[(ds,i,k)]
                for mode in ['filter','strict','fk']:
                    if not x['source_verified']:candidate=None
                    elif mode=='filter':candidate=None if x['strict']['sql'] else ''
                    else:
                        candidate=x[mode]['sql']
                        if clean_sql(candidate)==clean_sql(x['old_prediction']):candidate=None
                        elif candidate and x.get('value_snapped'):
                            from mtsql.schema.value_index import build_value_map,snap_literals
                            candidate=snap_literals(candidate,build_value_map(str(R/f'data/sparc/database/{t["db"]}/{t["db"]}.sqlite')))
                    raw[(ds,i,k,mode)]=candidate
                    if candidate is not None:jobs.add(('packet',(ds,candidate,t['gold'],t['db'])))
    path=H/'label_cache.pkl';cache=pickle.load(open(path,'rb')) if path.exists() else {}
    missing=sorted(jobs-cache.keys(),key=repr)
    save('evaluation_status.json',dict(state='labeling',total=len(missing),done=0))
    with ProcessPoolExecutor(8,initializer=E.B.init_worker) as pool:
        for n,(j,result) in enumerate(pool.map(worker,missing,chunksize=1),1):
            cache[j]=result
            if n%100==0:
                E.save_cache(path,cache);save('evaluation_status.json',dict(state='labeling',total=len(missing),done=n,unknowns=sum(v['error'] is not None for v in cache.values())))
    E.save_cache(path,cache)
    if any(v['error'] for v in cache.values()):raise RuntimeError('Unknown labels; cannot score')
    extra=json.loads((R/'src/experiments/e341_grain_audit/labels_extra_cosql.json').read_text())
    report=dict(datasets={},history='static output repair; model histories unchanged',primary='fk');events=[]
    for ds,ns in nses.items():
        S=ns['S'];base=ns['BASE'];tables={}
        for mode in ['baseline','filter','strict','fk']:
            table=copy.deepcopy(base)
            for i,t in enumerate(table):
                for k,c in enumerate(t['cands']):
                    c['normal']=dict(ts=bool(c['ok']),ex=cache[('ex',(ds,c['sql'],t['gold'],t['db']))]['value'])
                    ext=bool(c['ok'])
                    if ds=='cosql' and ext and (R/'src/experiments/e341_grain_audit/suite_cosql_extra_v1'/t['db']).exists():
                        v=extra['\x1f'.join((c['sql'],t['gold'],t['db']))];assert not v['error'];ext=bool(v['ok'])
                    c['extended']=dict(ts=ext,ex=c['normal']['ex'])
                    candidate=raw.get((ds,i,k,mode)) if mode!='baseline' else None
                    if candidate is not None:
                        packet=cache[('packet',(ds,candidate,t['gold'],t['db']))]['value']
                        c.update(sql=packet['sql'],raw=candidate,r4=packet['r4'],normal=packet['labels'][packet['sql']]['normal'],extended=packet['labels'][packet['sql']]['extended'])
                        for sql,value in packet['executions'].items():S._E[(t['db'],sql)]=value
            tables[mode]=table
        dsout={}
        for protocol in (['normal','extended'] if ds=='cosql' else ['normal']):
            results={}
            for mode,table in tables.items():
                S.set_ctx(table);chosen=[S.select(t,prune=False,use_route=False) for t in table];scores={}
                singles={}
                for metric in ['ts','ex']:
                    flags=[bool(c[protocol][metric]) for c in chosen];scores[metric]=E.metrics(table,flags)
                    singles[metric]=[E.metrics(table,[bool(t['cands'][k][protocol][metric]) for t in table]) for k in range(7)]
                    if mode=='baseline':
                        if metric=='ts':baseline_ts=flags
                    else:
                        bm=results['baseline']['pool'][metric];scores[metric].update(delta_qm=scores[metric]['qm']-bm['qm'],delta_im=scores[metric]['im']-bm['im'])
                coverage=[any(c[protocol]['ts'] for c in t['cands']) for t in table]
                results[mode]=dict(pool=scores,single_candidates=singles,oracle=E.metrics(table,coverage))
                if mode!='baseline':
                    flags=[bool(c[protocol]['ts']) for c in chosen];bd=E.flags_dialog(table,baseline_ts);ad=E.flags_dialog(table,flags)
                    results[mode]['ts_changes']=dict(turn_wins=sum(a and not b for a,b in zip(flags,baseline_ts)),turn_losses=sum(b and not a for a,b in zip(flags,baseline_ts)),dialogue_wins=sum(ad[d] and not bd[d] for d in bd),dialogue_losses=sum(bd[d] and not ad[d] for d in bd))
                print('SCORE',ds,protocol,mode,scores,flush=True)
            dsout[protocol]=results
        report['datasets'][ds]=dsout
    main=[d['normal']['fk']['pool'] for d in report['datasets'].values()]
    report['pass_gate']=all(m[k]['delta_qm']>=-1e-8 and m[k]['delta_im']>=-1e-8 for m in main for k in ['ts','ex']) and any(m[k]['delta_im']>1e-8 for m in main for k in ['ts','ex'])
    save('report.json',report);save('evaluation_status.json',dict(state='complete',pass_gate=report['pass_gate'],unknowns=0))
    save('status.json',dict(state='complete',pass_gate=report['pass_gate'],report='report.json'))

if __name__=='__main__':
    try:main()
    except Exception as exc:save('evaluation_status.json',dict(state='failed',error=repr(exc)));raise
