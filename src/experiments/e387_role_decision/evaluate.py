"""One bounded SQL pool; aggregate complete paired train only, six metrics."""
import copy,json,math,os,pickle,sys,time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];STAGE=sys.argv[1]
sys.path[:0]=[str(R),str(R/'src'),str(R/'src/experiments/e350_normalized_history'),str(R/'src/experiments/e364_semantic_beam')]
# Resolve the historical evaluator explicitly; its name equals this script's.
import importlib.util
spec=importlib.util.spec_from_file_location('reflection_labels',R/'src/experiments/e350_normalized_history/evaluate.py');E=importlib.util.module_from_spec(spec);sys.modules[spec.name]=E;spec.loader.exec_module(E)
from result_identity import install
from supplement_em import em_worker
install()
MODES=['role_replay','role_only','role_contract']
sp=importlib.util.spec_from_file_location('e385_contract',H.parent/'e357_contract_select/selector.py');C=importlib.util.module_from_spec(sp);sp.loader.exec_module(C)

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
                    ex={'value':c['labels']['ex'],'error':None};ts=bool(c['ok'])
                    if protocol=='extended' and ts and (R/'src/experiments/e341_grain_audit/suite_cosql_extra_v1'/t['db']).exists():
                        lab=extra['\x1f'.join((c['sql'],t['gold'],t['db']))];assert not lab['error'];ts=bool(lab['ok'])
                    c['labels']=dict(ts=ts,ex=bool(ex['value']),em=em[(c['sql'],t['gold'],t['db'])]['value']);c['ok']=ts
            def score(T):
                S.set_ctx(T);selector=C.Selector(S);selected=[selector.choose(t) for t in T]
                metrics={m:E.metrics(T,[bool(c['labels'][m]) for c in selected]) for m in ['em','ts','ex']}
                return metrics,[bool(c['labels']['ts']) for c in selected]
            bm,bf=score(table);bd=E.flags_dialog(table,bf);entry=dict(baseline=bm,chains={},pools={},copies={})
            old_flags=[[c['ok'] for c in t['cands']] for t in table]
            for mode,cs in new.items():
                current=[]
                for t,c in zip(table,cs):
                    lab=dict(c['packet']['labels'][c['sql']][protocol],em=em[(c['sql'],t['gold'],t['db'])]['value']);current.append(dict(sql=c['sql'],raw=c['raw'],r4=c['r4'],labels=lab,ok=lab['ts']))
                flags=[c['ok'] for c in current];pa=sum(not x for x in flags)/len(flags);phis=[];df=[];same=[]
                for k in range(7):
                    pb=sum(not f[k] for f in old_flags)/len(flags);joint=sum(not f and not old[k] for f,old in zip(flags,old_flags))/len(flags);den=math.sqrt(pa*(1-pa)*pb*(1-pb));phis.append((joint-pa*pb)/den if den else 0.);df.append(100*joint)
                    both=equal=0
                    for t,c,f,old in zip(table,current,flags,old_flags):
                        if f or old[k]:continue
                        both+=1;a,b=S.exq(c['sql'],t['db']),S.exq(t['cands'][k]['sql'],t['db']);equal+=bool(a and b and a['sig']==b['sig'])
                    same.append(100*equal/max(1,both))
                chain={m:E.metrics(table,[bool(c['labels'][m]) for c in current]) for m in ['em','ts','ex']};chain.update(mean_error_phi=sum(phis)/7,mean_double_fault_pct=sum(df)/7,mean_wrong_same_given_both_wrong_pct=sum(same)/7,new_covered_turns=sum(f and not any(old) for f,old in zip(flags,old_flags)),pool_plus_candidate_oracle=E.metrics(table,[f or any(old) for f,old in zip(flags,old_flags)]));entry['chains'][mode]=chain
                slices={}
                for name,ix in [('first',[i for i,t in enumerate(table) if int(t['tid'])==0]),('follow',[i for i,t in enumerate(table) if int(t['tid'])>0])]:
                    slices[name]=dict(turns=len(ix),correct=sum(flags[i] for i in ix),new_covered_turns=sum(flags[i] and not any(old_flags[i]) for i in ix))
                chain['slices']=slices
                chain['novel_cases']=[dict(did=t['did'],tid=t['tid'],db=t['db'],sql=current[i]['sql']) for i,t in enumerate(table) if flags[i] and not any(old_flags[i])]

                for position in ['add8']:
                    T=copy.deepcopy(table)
                    for t,c in zip(T,current):
                        if position=='add8':t['cands'].append(dict(c,slot=7))
                        else:t['cands'][3]=dict(c,slot=3)
                    m,f=score(T);di=E.flags_dialog(T,f)
                    selected_novel=[dict(did=t['did'],tid=t['tid']) for i,t in enumerate(T) if f[i] and not any(old_flags[i])]
                    slices={name:dict(turns=len(ix),correct=sum(f[i] for i in ix),turn_wins=sum(f[i] and not bf[i] for i in ix),turn_losses=sum(bf[i] and not f[i] for i in ix)) for name,ix in [('first',[i for i,t in enumerate(T) if int(t['tid'])==0]),('follow',[i for i,t in enumerate(T) if int(t['tid'])>0])]}
                    for metric in m:m[metric].update(delta_qm=m[metric]['qm']-bm[metric]['qm'],delta_im=m[metric]['im']-bm[metric]['im'])
                    entry['pools'][mode+'_'+position]=dict(metrics=m,slices=slices,ts_flags=f,selected_novel=selected_novel,ts_changes=dict(turn_wins=sum(a and not b for a,b in zip(f,bf)),turn_losses=sum(b and not a for a,b in zip(f,bf)),dialogue_wins=sum(di[d] and not bd[d] for d in bd),dialogue_losses=sum(bd[d] and not di[d] for d in bd)),oracle=E.metrics(T,[any(c['ok'] for c in t['cands']) for t in T]))
            for position in ['add8']:
                values=[]
                for slot in [6]:
                    T=copy.deepcopy(table)
                    for t in T:
                        c=dict(t['cands'][slot],slot=7 if position=='add8' else 3)
                        if position=='add8':t['cands'].append(c)
                        else:t['cands'][3]=c
                    m,_=score(T);values.append(dict(slot=slot,metrics=m))
                entry['copies'][position]=values
            protocols[protocol]=entry
        out['datasets'][ds]=protocols
    d=out['datasets']['sparc']['normal'];arm='role_contract';m=d['pools'][arm+'_add8']['metrics']
    controls=[d['baseline'],d['pools']['role_replay_add8']['metrics']]
    clone=next(x['metrics'] for x in d['copies']['add8'] if x['slot']==6)
    checks=dict(no_ts_ex_regression=all(m[k][j]>=c[k][j]-1e-8 for c in controls for k in ['ts','ex'] for j in ['qm','im']),
        higher_pool_im=all(m['ts']['im']>c['ts']['im']+1e-8 for c in controls+[clone]),
        selected_novel_answer=len(d['pools'][arm+'_add8']['selected_novel'])>=1)
    out['candidate_gates']={arm:dict(pass_gate=all(checks.values()),checks=checks)}
    out['recommended_arm']=arm if all(checks.values()) else None
    out['migration']='disabled_by_user; full SParC train only; positive coverage retained even on pool gate failure'
    out['factorial_pool_deltas']={a+'_vs_'+b:{k:{j:d['pools'][a+'_add8']['metrics'][k][j]-d['pools'][b+'_add8']['metrics'][k][j] for j in ['qm','im']} for k in ['em','ts','ex']} for a,b in [('role_only','role_replay'),('role_contract','role_replay'),('role_contract','role_only')]}
    old_novel=json.loads((H.parent/'e382_output_envelope/matched_runner/report_sparc.json').read_text())['datasets']['sparc']['normal']['chains']['bound_first']['novel_cases']
    target={(str(x['did']),x['tid']) for x in old_novel};tracking=[]
    for t in nses['sparc']['BASE']:
        if (str(t['did']),t['tid']) not in target:continue
        row=dict(did=t['did'],tid=t['tid'],db=t['db'],question=t['q'],gold=t['gold'],arms={})
        rawturn=next(z for x in read('sparc') if x['did']==str(t['did']) for z in x['turns'] if z['tid']==t['tid'])
        for mode,tr in rawturn['arms'].items():
            p=cache['sparc',tr['committed_sql'],t['gold'],t['db']]['value'];row['arms'][mode]=dict(sql=p['sql'],labels=p['labels'][p['sql']]['normal'])
        tracking.append(row)
    out['e381_five_tracking']=tracking
    counts={mode:dict(triggered=0,accepted=0,abstained=0,invalid=0,observed_equalities=0,chosen_roles=0) for mode in MODES}
    for dialog in read('sparc'):
        for turn in dialog['turns']:
            for mode,a in turn['arms'].items():
                dec=a.get('role_decision',{});v=counts[mode]
                if dec.get('triggered'):
                    v['triggered']+=1;v['accepted']+=bool(dec.get('accepted'));v['abstained']+=not bool(dec.get('accepted'));v['invalid']+=bool(dec.get('errors'))
                for ob in a.get('role_observation',[]):v['chosen_roles']+=1;v['observed_equalities']+=ob['column_equalities_observed_in_one_scope']
    out['role_decision_diagnostics']=counts
    save(f'report_{STAGE}.json',out);return out

def main():
    nses={STAGE:E.load_frozen()[STAGE]}
    nses[STAGE]['BASE']=json.loads((H.parent/'e383_baseline_interface/pool_sparc_scoped_values.json').read_text())
    meta={ds:{(str(t['did']),int(t['tid'])):t for t in ns['BASE']} for ds,ns in nses.items()}
    p=H/'candidate_cache.pkl';seed=R/'src/experiments/e386_state_causality/candidate_cache.pkl';cache=pickle.loads((p if p.exists() else seed).read_bytes())
    ep=H/'em_cache.pkl';em=pickle.loads((ep if ep.exists() else R/'src/experiments/e386_state_causality/em_cache.pkl').read_bytes())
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
