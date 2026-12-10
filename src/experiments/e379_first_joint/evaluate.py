"""One bounded SQL pool; aggregate complete paired train only, six metrics."""
import copy,json,math,os,pickle,sys,time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
sys.path[:0]=[str(R),str(R/'src'),str(R/'src/experiments/e350_normalized_history'),str(R/'src/experiments/e364_semantic_beam')]
# Resolve the historical evaluator explicitly; its name equals this script's.
import importlib.util
spec=importlib.util.spec_from_file_location('reflection_labels',R/'src/experiments/e350_normalized_history/evaluate.py');E=importlib.util.module_from_spec(spec);sys.modules[spec.name]=E;spec.loader.exec_module(E)
from result_identity import install
from supplement_em import em_worker
install()
STAGE=sys.argv[1]
MODES=['p0_control','p0_first','p6_control','p6_first']

def save(name,value):
    p=H/(name+'.tmp');p.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');p.replace(H/name)
def read(ds):
    p=H/f'dialogs_{ds}.jsonl'
    if not p.exists():return []
    raw=p.read_text();lines=raw.splitlines()
    if raw and not raw.endswith('\n'):lines=lines[:-1]
    return list(map(json.loads,lines))
def validate(rows,meta):
    assert len(rows)==len({x['did'] for x in rows})
    for d in rows:
        assert [t['tid'] for t in d['turns']]==list(range(len(d['turns'])))
        for t in d['turns']:
            target=meta[(str(d['did']),int(t['tid']))];assert target['db']==d['db'] and set(t['arms'])==set(MODES)
            for arm in t['arms'].values():assert arm['question']==target['q'] and arm['response'].strip() and arm['requests']

def aggregate(nses,cache,em):
    with (R/'src/experiments/e363_parser_integrity/label_cache.pkl').open('rb') as f:old_labels=pickle.load(f)
    extra=json.loads((R/'src/experiments/e341_grain_audit/labels_extra_cosql.json').read_text());out=dict(datasets={},definition='Full mirrored train, frozen selection proxy, one hard vote per added candidate; six metrics')
    for ds,ns in nses.items():
        S=ns['S'];base=ns['BASE'];lookup={(str(d['did']),t['tid']):t for d in read(ds) for t in d['turns']};assert len(lookup)==len(base)
        new={}
        for mode in MODES:
            cs=[]
            for t in base:
                tr=lookup[(str(t['did']),int(t['tid']))]['arms'][mode];p=cache[(ds,tr['committed_sql'],t['gold'],t['db'])]['value']
                for sql,execution in p['executions'].items():S._E[(t['db'],sql)]=execution
                cs.append(dict(sql=p['sql'],raw=tr['committed_sql'],r4=p['r4'],packet=p))
            new[mode]=cs
        protocols={}
        for protocol in (['normal','extended'] if ds=='cosql' else ['normal']):
            table=copy.deepcopy(base)
            for t in table:
                for c in t['cands']:
                    ex=old_labels[('ex',(ds,c['sql'],t['gold'],t['db']))];assert ex['error'] is None;ts=bool(c['ok'])
                    if protocol=='extended' and ts and (R/'src/experiments/e341_grain_audit/suite_cosql_extra_v1'/t['db']).exists():
                        lab=extra['\x1f'.join((c['sql'],t['gold'],t['db']))];assert not lab['error'];ts=bool(lab['ok'])
                    c['labels']=dict(ts=ts,ex=bool(ex['value']),em=em[(c['sql'],t['gold'],t['db'])]['value']);c['ok']=ts
            def score(T):
                S.set_ctx(T);selected=[S.select(t,prune=False,use_route=False) for t in T]
                metrics={m:E.metrics(T,[bool(c['labels'][m]) for c in selected]) for m in ['em','ts','ex']}
                return metrics,[bool(c['labels']['ts']) for c in selected]
            bm,bf=score(table);bd=E.flags_dialog(table,bf);entry=dict(baseline=bm,chains={},pools={},copies={})
            old_flags=[[c['ok'] for c in t['cands']] for t in table];currents={}
            for mode,cs in new.items():
                current=[]
                for t,c in zip(table,cs):
                    lab=dict(c['packet']['labels'][c['sql']][protocol],em=em[(c['sql'],t['gold'],t['db'])]['value']);current.append(dict(sql=c['sql'],raw=c['raw'],r4=c['r4'],labels=lab,ok=lab['ts']))
                currents[mode]=current
                flags=[c['ok'] for c in current];pa=sum(not x for x in flags)/len(flags);phis=[];df=[];same=[]
                for k in range(7):
                    pb=sum(not f[k] for f in old_flags)/len(flags);joint=sum(not f and not old[k] for f,old in zip(flags,old_flags))/len(flags);den=math.sqrt(pa*(1-pa)*pb*(1-pb));phis.append((joint-pa*pb)/den if den else 0.);df.append(100*joint)
                    both=equal=0
                    for t,c,f,old in zip(table,current,flags,old_flags):
                        if f or old[k]:continue
                        both+=1;a,b=S.exq(c['sql'],t['db']),S.exq(t['cands'][k]['sql'],t['db']);equal+=bool(a and b and a['sig']==b['sig'])
                    same.append(100*equal/max(1,both))
                chain={m:E.metrics(table,[bool(c['labels'][m]) for c in current]) for m in ['em','ts','ex']};chain.update(mean_error_phi=sum(phis)/7,mean_double_fault_pct=sum(df)/7,mean_wrong_same_given_both_wrong_pct=sum(same)/7,new_covered_turns=sum(f and not any(old) for f,old in zip(flags,old_flags)),pool_plus_candidate_oracle=E.metrics(table,[f or any(old) for f,old in zip(flags,old_flags)]));entry['chains'][mode]=chain
                for position in ['add8']:
                    T=copy.deepcopy(table)
                    for t,c in zip(T,current):
                        if position=='add8':t['cands'].append(dict(c,slot=7))
                        else:t['cands'][3]=dict(c,slot=3)
                    m,f=score(T);di=E.flags_dialog(T,f)
                    for metric in m:m[metric].update(delta_qm=m[metric]['qm']-bm[metric]['qm'],delta_im=m[metric]['im']-bm[metric]['im'])
                    entry['pools'][mode+'_'+position]=dict(metrics=m,ts_changes=dict(turn_wins=sum(a and not b for a,b in zip(f,bf)),turn_losses=sum(b and not a for a,b in zip(f,bf)),dialogue_wins=sum(di[d] and not bd[d] for d in bd),dialogue_losses=sum(bd[d] and not di[d] for d in bd)),oracle=E.metrics(T,[any(c['ok'] for c in t['cands']) for t in T]))
            for position in ['add8']:
                values=[]
                for slot in range(7):
                    T=copy.deepcopy(table)
                    for t in T:
                        c=dict(t['cands'][slot],slot=7 if position=='add8' else 3)
                        if position=='add8':t['cands'].append(c)
                        else:t['cands'][3]=c
                    m,_=score(T);values.append(dict(slot=slot,metrics=m))
                entry['copies'][position]=values
            plans={'joint_control':('p0_control','p6_control'),'p0_only':('p0_first','p6_control'),'p6_only':('p0_control','p6_first'),'joint_first':('p0_first','p6_first'),'submit_only':('p0_first','p6_first')}
            for name,pair in plans.items():
                T=copy.deepcopy(table)
                for i,t in enumerate(T):
                    aa=('p0_control','p6_control') if name=='submit_only' and int(t['tid'])>0 else pair
                    for slot,arm in zip([0,6],aa):t['cands'][slot]=dict(currents[arm][i],slot=slot)
                m,f=score(T);di=E.flags_dialog(T,f)
                for metric in m:m[metric].update(delta_qm=m[metric]['qm']-bm[metric]['qm'],delta_im=m[metric]['im']-bm[metric]['im'])
                slices={}
                for label,mask in [('first',[int(t['tid'])==0 for t in T]),('follow',[int(t['tid'])>0 for t in T])]:
                    ids=[i for i,b in enumerate(mask) if b]
                    slices[label]=dict(n=len(ids),qm_ts=100*sum(f[i] for i in ids)/len(ids),oracle_ts=100*sum(any(c['ok'] for c in T[i]['cands']) for i in ids)/len(ids),new_covered=sum(any(c['ok'] for c in T[i]['cands']) and not any(old_flags[i]) for i in ids),new_covered_selected=sum(f[i] and not any(old_flags[i]) for i in ids),lost_coverage=sum(any(old_flags[i]) and not any(c['ok'] for c in T[i]['cands']) for i in ids))
                entry['pools'][name]=dict(metrics=m,slices=slices,ts_changes=dict(turn_wins=sum(a and not b for a,b in zip(f,bf)),turn_losses=sum(b and not a for a,b in zip(f,bf)),dialogue_wins=sum(di[d] and not bd[d] for d in bd),dialogue_losses=sum(bd[d] and not di[d] for d in bd)),oracle=E.metrics(T,[any(c['ok'] for c in t['cands']) for t in T]))
            protocols[protocol]=entry
        out['datasets'][ds]=protocols
    checks={}
    for ds,protocols in out['datasets'].items():
        d=protocols['normal'];m=d['pools']['joint_first']['metrics'];control=d['pools']['joint_control']['metrics'];base=d['baseline']
        comparators=[base,control,d['pools']['p0_only']['metrics'],d['pools']['p6_only']['metrics']]
        good=all(m[k][j]>=c[k][j]-1e-8 for c in comparators for k in ['ts','ex'] for j in ['qm','im']) and all(m['ts']['im']>c['ts']['im']+1e-8 for c in [base,control])
        sl=d['pools']['joint_first']['slices'];cl=d['pools']['joint_control']['slices'];good=good and sl['first']['qm_ts']>=cl['first']['qm_ts']-1e-8 and all(sl['follow'][k]>=cl['follow'][k]-1e-8 for k in ['qm_ts','oracle_ts'])
        if ds=='cosql':
            ext=protocols['extended']['pools']['joint_first']['metrics'];good=good and all(ext[k]['delta_qm']>=-1e-8 and ext[k]['delta_im']>=-1e-8 for k in ['ts','ex'])
        checks[ds]=bool(good)
    out['candidate_gates']={'joint_first':dict(pass_gate=all(checks.values()),datasets=checks)};out['recommended_arm']='joint_first' if all(checks.values()) else None;save(f'report_{STAGE}.json',out);return out

def main():
    nses={STAGE:E.load_frozen()[STAGE]};meta={ds:{(str(t['did']),int(t['tid'])):t for t in ns['BASE']} for ds,ns in nses.items()}
    p=H/'candidate_cache.pkl';seed=R/'src/experiments/e376_chainrw_retrieval/candidate_cache.pkl';cache=pickle.loads((p if p.exists() else seed).read_bytes())
    ep=H/'em_cache.pkl';em=pickle.loads((ep if ep.exists() else R/'src/experiments/e376_chainrw_retrieval/em_cache.pkl').read_bytes())
    with ProcessPoolExecutor(8,initializer=E.B.init_worker) as pool:
        while True:
            jobs=set();complete=True
            for ds in [STAGE]:
                s=H/f'status_{ds}.json';status=json.loads(s.read_text()) if s.exists() else {};complete&=status.get('state')=='complete'
                if status.get('state')=='failed':raise RuntimeError('Generation failed, no complete metrics')
                rows=read(ds);validate(rows,meta[ds])
                for d in rows:
                    for t in d['turns']:
                        x=meta[ds][(str(d['did']),int(t['tid']))]
                        for arm in t['arms'].values():jobs.add((ds,arm['committed_sql'],x['gold'],x['db']))
            for n,(key,result) in enumerate(pool.map(E.job_worker,sorted(jobs-cache.keys()),chunksize=1),1):
                cache[key]=result
                if n%50==0:E.save_cache(p,cache)
            E.save_cache(p,cache);unknown=sum(bool(cache[k]['error']) for k in jobs);save(f'evaluation_status_{STAGE}.json',dict(state='labeling_without_accuracy',complete_sql_labels=len(jobs),unknowns=unknown,generation_complete=complete))
            if complete:break
            time.sleep(30)
        if unknown:raise RuntimeError('Unknown candidate tasks, no complete metrics')
        em_jobs={(c['sql'],t['gold'],t['db']) for ns in nses.values() for t in ns['BASE'] for c in t['cands']}
        em_jobs.update((cache[k]['value']['sql'],k[2],k[3]) for k in jobs)
        for n,(key,result) in enumerate(pool.map(em_worker,sorted(em_jobs-em.keys()),chunksize=1),1):
            em[key]=result
            if n%100==0:E.save_cache(ep,em);save(f'evaluation_status_{STAGE}.json',dict(state='supplementing_em',complete_em_labels=sum(k in em for k in em_jobs),total_em_labels=len(em_jobs)))
        E.save_cache(ep,em)
        if any(em[k]['error'] for k in em_jobs):raise RuntimeError('Unknown EM tasks, no complete six metrics')
    report=aggregate(nses,cache,em);save(f'evaluation_status_{STAGE}.json',dict(state='complete',candidate_gates=report['candidate_gates'],recommended_arm=report['recommended_arm'],unknowns=0))

if __name__=='__main__':
    try:main()
    except Exception as exc:save(f'evaluation_status_{STAGE}.json',dict(state='failed',error=repr(exc)));raise
