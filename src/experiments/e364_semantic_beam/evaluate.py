#!/usr/bin/env python3
"""Full-run-only performance. Stream labels through one reused bounded pool."""
import copy,json,math,os,pickle,sys,time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
os.chdir(R);sys.path[:0]=[str(R),str(R/'src'),str(R/'src/experiments/e350_normalized_history')]
import evaluate as E
from result_identity import install
install()

def save(name,value):(H/name).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
def records(ds):
    p=H/f'dialogs_{ds}.jsonl'
    if not p.exists():return []
    raw=p.read_bytes().decode(errors='ignore');lines=raw.splitlines()
    if raw and not raw.endswith('\n'):lines=lines[:-1]
    return [json.loads(l) for l in lines]

def validate(rows,meta):
    ids=[d['did'] for d in rows];assert len(ids)==len(set(ids))
    for d in rows:
        assert [int(t['tid']) for t in d['turns']]==list(range(len(d['turns'])))
        for t in d['turns']:
            m=meta[(str(d['did']),int(t['tid']))];assert d['db']==m['db'];assert set(t['arms'])=={'control','semantic'}
            for a in t['arms'].values():
                assert a['response'].strip() and a['prompt_sha256'] and a['question']==m['q'];assert set(a['tracks'])=={'A','B'}

def aggregate(nses,cache):
    oldcache=pickle.load(open(R/'src/experiments/e363_parser_integrity/label_cache.pkl','rb'))
    extra=json.loads((R/'src/experiments/e341_grain_audit/labels_extra_cosql.json').read_text())
    report=dict(datasets={},definition='Complete mirrored train, hard votes, static selection proxy; no dev claim')
    for ds,ns in nses.items():
        S=ns['S'];base=ns['BASE'];data=records(ds);meta={(str(t['did']),int(t['tid'])):t for t in base};validate(data,meta)
        lookup={(str(d['did']),int(t['tid'])):t for d in data for t in d['turns']};assert len(lookup)==len(base)
        new={}
        for mode in ['control','semantic']:
            for track in ['A','B']:
                cs=[]
                for t in base:
                    tr=lookup[(str(t['did']),int(t['tid']))]['arms'][mode]['tracks'][track]
                    p=cache[(ds,tr['sql'],t['gold'],t['db'])]['value']
                    for sql,v in p['executions'].items():S._E[(t['db'],sql)]=v
                    cs.append(dict(sql=p['sql'],raw=tr['sql'],r4=p['r4'],normal=p['labels'][p['sql']]['normal'],extended=p['labels'][p['sql']]['extended']))
                new[mode+'_'+track]=cs
        protocols={}
        for protocol in (['normal','extended'] if ds=='cosql' else ['normal']):
            table=copy.deepcopy(base)
            for t in table:
                for c in t['cands']:
                    ex=oldcache[('ex',(ds,c['sql'],t['gold'],t['db']))];assert not ex['error']
                    ts=bool(c['ok'])
                    if protocol=='extended' and ts and (R/'src/experiments/e341_grain_audit/suite_cosql_extra_v1'/t['db']).exists():
                        v=extra['\x1f'.join((c['sql'],t['gold'],t['db']))];assert not v['error'];ts=bool(v['ok'])
                    c['labels']=dict(ts=ts,ex=bool(ex['value']));c['ok']=ts
            def score(T):
                S.set_ctx(T);chosen=[S.select(t,prune=False,use_route=False) for t in T]
                return {metric:E.metrics(T,[c['labels'][metric] for c in chosen]) for metric in ['ts','ex']},[bool(c['labels']['ts']) for c in chosen]
            bm,bflags=score(table);bd=E.flags_dialog(table,bflags)
            out=dict(baseline=bm,chains={},pools={},copies={},pair_oracles={},single_add8={})
            oldflags=[[c['labels']['ts'] for c in t['cands']] for t in table]
            for name,cs in new.items():
                oks=[c[protocol]['ts'] for c in cs];entry={m:E.metrics(table,[c[protocol][m] for c in cs]) for m in ['ts','ex']}
                n=len(table);pa=sum(not x for x in oks)/n;phis=[];double=[];same=[]
                for k in range(7):
                    pb=sum(not row[k] for row in oldflags)/n;joint=sum(not x and not row[k] for x,row in zip(oks,oldflags))/n
                    den=math.sqrt(pa*(1-pa)*pb*(1-pb));phis.append((joint-pa*pb)/den if den else 0);double.append(100*joint)
                    both=sum(not x and not row[k] for x,row in zip(oks,oldflags));equal=0
                    for t,c,x,row in zip(table,cs,oks,oldflags):
                        if x or row[k]:continue
                        a=S.exq(c['sql'],t['db']);b=S.exq(t['cands'][k]['sql'],t['db']);equal+=bool(a and b and a['sig']==b['sig'])
                    same.append(100*equal/max(1,both))
                entry.update(mean_error_phi=sum(phis)/7,mean_double_fault_pct=sum(double)/7,mean_wrong_same_given_both_wrong_pct=sum(same)/7,
                    new_covered_turns=sum(x and not any(old) for x,old in zip(oks,oldflags)))
                out['chains'][name]=entry
                T=copy.deepcopy(table)
                for t,c in zip(T,cs):t['cands'].append(dict(c,slot=7,labels=c[protocol],ok=c[protocol]['ts']))
                sm,sf=score(T)
                for metric in ['ts','ex']:sm[metric].update(delta_qm=sm[metric]['qm']-bm[metric]['qm'],delta_im=sm[metric]['im']-bm[metric]['im'])
                out['single_add8'][name]=sm
            def run_pair(mode,position,copy_slots=None):
                T=copy.deepcopy(table)
                for i,t in enumerate(T):
                    if copy_slots is None:
                        a=dict(new[mode+'_A'][i],labels=new[mode+'_A'][i][protocol],ok=new[mode+'_A'][i][protocol]['ts'])
                        b=dict(new[mode+'_B'][i],labels=new[mode+'_B'][i][protocol],ok=new[mode+'_B'][i][protocol]['ts'])
                    else:a,b=[dict(t['cands'][k]) for k in copy_slots]
                    if position=='append2':t['cands']+=[dict(a,slot=7),dict(b,slot=8)]
                    else:t['cands'][2]=dict(a,slot=2);t['cands'].append(dict(b,slot=7))
                metrics,flags=score(T);di=E.flags_dialog(T,flags)
                for m in ['ts','ex']:metrics[m].update(delta_qm=metrics[m]['qm']-bm[m]['qm'],delta_im=metrics[m]['im']-bm[m]['im'])
                coverage=[any(c['labels']['ts'] for c in t['cands']) for t in T]
                return dict(metrics=metrics,ts_changes=dict(turn_wins=sum(a and not b for a,b in zip(flags,bflags)),turn_losses=sum(b and not a for a,b in zip(flags,bflags)),dialogue_wins=sum(di[d] and not bd[d] for d in bd),dialogue_losses=sum(bd[d] and not di[d] for d in bd)),oracle=E.metrics(T,coverage))
            for pos in ['append2','replace2_add8']:
                out['copies'][pos]=[dict(slots=list(slots),**run_pair(None,pos,slots)) for slots in [(0,3),(0,5),(3,5)]]
                for mode in ['control','semantic']:out['pools'][mode+'_'+pos]=run_pair(mode,pos)
            for mode in ['control','semantic']:
                pairflags=[a[protocol]['ts'] or b[protocol]['ts'] for a,b in zip(new[mode+'_A'],new[mode+'_B'])]
                coverage=[flag or any(old) for flag,old in zip(pairflags,oldflags)]
                out['pair_oracles'][mode]=dict(pair_only=E.metrics(table,pairflags),with_original_pool=E.metrics(table,coverage),
                    newly_covered_turns=sum(flag and not any(old) for flag,old in zip(pairflags,oldflags)))
                both=sum(not a[protocol]['ts'] and not b[protocol]['ts'] for a,b in zip(new[mode+'_A'],new[mode+'_B']))
                equal=0
                for t,a,b in zip(table,new[mode+'_A'],new[mode+'_B']):
                    if a[protocol]['ts'] or b[protocol]['ts']:continue
                    x,y=S.exq(a['sql'],t['db']),S.exq(b['sql'],t['db']);equal+=bool(x and y and x['sig']==y['sig'])
                out['pair_oracles'][mode].update(both_wrong_turns=both,wrong_same_given_both_wrong_pct=100*equal/max(1,both))
            protocols[protocol]=out
        report['datasets'][ds]=protocols
    gates={}
    for pos in ['append2','replace2_add8']:
        checks={}
        for ds,protocols in report['datasets'].items():
            e=protocols['normal'];main=e['pools']['semantic_'+pos]['metrics'];control=e['pools']['control_'+pos]['metrics'];copies=[c['metrics'] for c in e['copies'][pos]]
            good=all(main[m]['delta_qm']>=-1e-8 and main[m]['delta_im']>=-1e-8 for m in ['ts','ex']) and main['ts']['delta_im']>1e-8
            good=good and all(main[m][k]>=c[m][k]-1e-8 for c in [control]+copies for m in ['ts','ex'] for k in ['qm','im'])
            if ds=='cosql':
                ext=protocols['extended']['pools']['semantic_'+pos]['metrics'];good=good and all(ext[m]['delta_qm']>=-1e-8 and ext[m]['delta_im']>=-1e-8 for m in ['ts','ex'])
            checks[ds]=bool(good)
        gates[pos]=dict(pass_gate=all(checks.values()),datasets=checks)
    report['gates']=gates;report['dev_position']=next((p for p in ['append2','replace2_add8'] if gates[p]['pass_gate']),None)
    save('report.json',report);return report

def main():
    # Serialize with any earlier official evaluation pool.
    while True:
        p=R/'src/experiments/e365_parser_fullstack/status.json'
        if p.exists() and json.loads(p.read_text()).get('state') in ['complete','failed']:break
        time.sleep(15)
    nses=E.load_frozen();meta={ds:{(str(t['did']),int(t['tid'])):t for t in ns['BASE']} for ds,ns in nses.items()}
    path=H/'candidate_cache.pkl';cache=pickle.load(open(path,'rb')) if path.exists() else {}
    with ProcessPoolExecutor(8,initializer=E.B.init_worker) as pool:
        while True:
            jobs=set();complete=True
            for ds in ['sparc','cosql']:
                p=H/f'status_{ds}.json';status=json.loads(p.read_text()) if p.exists() else {}
                if status.get('state')=='failed':raise RuntimeError('Generation failed; no complete score')
                complete&=status.get('state')=='complete'
                data=records(ds);validate(data,meta[ds])
                for d in data:
                    for t in d['turns']:
                        m=meta[ds][(str(d['did']),int(t['tid']))]
                        for arm in t['arms'].values():
                            for track in arm['tracks'].values():jobs.add((ds,track['sql'],m['gold'],m['db']))
            todo=sorted(jobs-cache.keys(),key=repr)
            for n,(j,result) in enumerate(pool.map(E.job_worker,todo,chunksize=1),1):
                cache[j]=result
                if n%50==0:E.save_cache(path,cache)
            E.save_cache(path,cache);unknowns=sum(v['error'] is not None for v in cache.values())
            save('evaluation_status.json',dict(state='labeling_without_accuracy',complete_sql_labels=len(cache),unknowns=unknowns,generation_complete=complete))
            if complete:break
            time.sleep(30)
    if unknowns:raise RuntimeError('Unknown SQL tasks; no complete score')
    report=aggregate(nses,cache);save('evaluation_status.json',dict(state='complete',gates=report['gates'],dev_position=report['dev_position']))

if __name__=='__main__':
    try:main()
    except Exception as exc:save('evaluation_status.json',dict(state='failed',error=repr(exc)));raise
