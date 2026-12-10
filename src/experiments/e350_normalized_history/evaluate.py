#!/usr/bin/env python3
"""Stream labels without interim accuracy; aggregate only after both full runs."""
import copy,hashlib,importlib.util,json,os,pickle,signal,sqlite3,sys,time
from pathlib import Path
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
H=Path(__file__).resolve().parent;R=H.parents[2]
os.chdir(R);os.environ.update(UGROUND='1',IXPREF='1',NOJ2='1',NOR4PREF='1',UNCAST='1',R2_PREC='1',NP='8',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
sys.path[:0]=[str(R),str(R/'src'),str(R/'src/experiments/e273_select_train'),str(R/'src/experiments/e278_train_testsuite')]
sp=importlib.util.spec_from_file_location('e345_bound',R/'src/experiments/e345_dev_fullstack/run.py');B=importlib.util.module_from_spec(sp);sp.loader.exec_module(B)
from eval.exec_eval import postprocess,remove_distinct

def normalize(s):return remove_distinct(postprocess(s)) if s else s

def execute(sql,path,typed=True):
    con=sqlite3.connect(f'file:{path}?mode=ro',uri=True);con.text_factory=lambda b:b.decode(errors='ignore');start=time.monotonic()
    con.set_progress_handler(lambda:int(time.monotonic()-start>10),10000)
    try:
        cur=con.execute(sql);rows=cur.fetchmany(200001 if typed else 20000)
        if typed and len(rows)>200000:raise MemoryError('execution row budget, unknown')
        if typed:return rows
        if cur.description is None:return None
        cols=tuple(c[0].lower() for c in cur.description);rr=[tuple('' if v is None else str(v) for v in row) for row in rows]
        if len(rr)>20000:rr=rr[:20000] # Same frozen selection signature cap; label execution is untruncated.
        return dict(sig=(tuple(sorted(rr)),len(cols)) if rr else ((),cols),cols=cols,n=len(rr),ncol=len(cols))
    except sqlite3.Error as exc:
        if 'interrupt' in str(exc).lower():raise TimeoutError('SQLite execution timeout') from exc
        return None
    finally:con.close()

def target_label(ds,sql,gold,db):
    from bounded_match import compare_pair
    pred,g=normalize(sql),normalize(gold);ordered='order by' in g.lower()
    original=R/f'data/sparc/database/{db}/{db}.sqlite'
    ex=False if not pred.strip() else bool(compare_pair(original,pred,g,ordered))
    def suite_ok(directory):
        if not ex:return False
        for path in sorted((directory/db).glob('*.sqlite'))[:999]:
            same=compare_pair(path,pred,g,ordered)
            if same is False:return False
        return True
    normal=dict(ex=ex,ts=suite_ok(R/'src/experiments/e278_train_testsuite/suite_train'))
    extended=dict(normal);extra=R/'src/experiments/e341_grain_audit/suite_cosql_extra_v1'
    if ds=='cosql' and normal['ts'] and (extra/db).exists():extended['ts']=suite_ok(extra)
    return dict(normal=normal,extended=extended)

def save_cache(path,cache):
    tmp=path.with_suffix('.tmp');tmp.write_bytes(pickle.dumps(cache));tmp.replace(path)

def job_worker(job):
    ds,raw,gold,db=job
    hit=[False]
    def expired(*_):
        hit[0]=True;raise TimeoutError('candidate prepare+label hard180s timeout')
    signal.signal(signal.SIGALRM,expired);signal.alarm(180)
    try:
        import sel as S
        _,(sql,r4)=S._prep_one((raw,db))
        if hit[0]:raise TimeoutError('preparation swallowed deadline')
        n=normalize(sql);vals={}
        for s in set([sql,n]):vals[s]=execute(s,R/f'data/sparc/database/{db}/{db}.sqlite',typed=False)
        labels={sql:target_label(ds,sql,gold,db)}
        if n!=sql:
            if normalize(n)==normalize(sql):labels[n]=copy.deepcopy(labels[sql])
            else:labels[n]=target_label(ds,n,gold,db)
        return job,dict(value=dict(sql=sql,normalized=n,r4=r4,executions=vals,labels=labels),error=None)
    except Exception as exc:return job,dict(value=None,error=repr(exc))
    finally:signal.alarm(0)

def read_dialogs(ds):
    p=H/f'dialogs_{ds}.jsonl'
    if not p.exists():return []
    raw=p.read_bytes().decode('utf-8',errors='ignore');lines=raw.splitlines()
    if raw and not raw.endswith('\n'):lines=lines[:-1] # A currently-being-written final line is not a completed record.
    return [json.loads(l) for l in lines]

def gather(meta):
    jobs=set()
    for ds in ['sparc','cosql']:
        for d in read_dialogs(ds):
            for turn in d['turns']:
                t=meta[ds][(d['did'],int(turn['tid']))]
                assert d['db']==t['db']
                for a,tr in turn['arms'].items():
                    assert tr['question']==t['q'];jobs.add((ds,tr['pred_sql'] or '',t['gold'],t['db']))
    return jobs

def load_frozen():
    nses={}
    for ds in ['sparc','cosql']:
        sys.argv=['frozen',ds,'train'];ns={'__name__':'frozen_selector'}
        source=(R/'src/experiments/e339_diverse_prompts/div_eval.py').read_text().split('for nm in names:')[0]
        exec(compile(source,'frozen_div_eval','exec'),ns);nses[ds]=ns
    return nses

def flags_dialog(table,ok):
    by=defaultdict(list)
    for t,b in zip(table,ok):by[str(t['did'])].append(bool(b))
    return {d:all(v) for d,v in by.items()}

def metrics(table,ok):
    ds=flags_dialog(table,ok)
    return dict(qm=100*sum(ok)/len(ok),im=100*sum(ds.values())/len(ds),n=len(ok),n_dialogues=len(ds))

def aggregate(nses,cache):
    if any(v['error'] for v in cache.values()):raise RuntimeError('Unknown candidate labels; cannot aggregate')
    report={'datasets':{},'definition':'full mirrored train, frozen selection proxy; no formal dev claim'}
    extra=json.loads((R/'src/experiments/e341_grain_audit/labels_extra_cosql.json').read_text())
    for ds,ns in nses.items():
        from trace_integrity import validate_completed_dialogues
        completed=read_dialogs(ds);validate_completed_dialogues(completed)
        base=ns['BASE'];S=ns['S'];lookup={(d['did'],int(t['tid'])):t for d in completed for t in d['turns']}
        assert len(lookup)==len(base) and all((str(t['did']),int(t['tid'])) in lookup for t in base)
        modes={};chains={}
        for arm in ['own','pool_raw','pool_norm']:
            for suffix in ['raw','normalized']:
                mode=arm+'_'+suffix;cs=[]
                for t in base:
                    tr=lookup[(str(t['did']),int(t['tid']))]['arms'][arm]
                    packet=cache[(ds,tr['pred_sql'] or '',t['gold'],t['db'])]['value'];sql=packet['sql'] if suffix=='raw' else packet['normalized']
                    for s,v in packet['executions'].items():S._E[(t['db'],s)]=v
                    cs.append(dict(sql=sql,raw=sql,r4=packet['r4'],label=packet['labels'][sql]))
                chains[mode]=cs
        dsout={}
        for ext in ([False,True] if ds=='cosql' else [False]):
            label_key='extended' if ext else 'normal';table=copy.deepcopy(base)
            if ext:
                for t in table:
                    for c in t['cands']:
                        if c['ok'] and (R/'src/experiments/e341_grain_audit/suite_cosql_extra_v1'/t['db']).exists():
                            v=extra['\x1f'.join((c['sql'],t['gold'],t['db']))]
                            if v['error']:raise RuntimeError('Unknown frozen supplemental label')
                            c['ok']=v['ok']
            def score(T):
                S.set_ctx(T);w=[S.select(t,prune=False,use_route=False) for t in T];ok=[bool(c['ok']) for c in w]
                return metrics(T,ok),ok
            bm,bok=score(table);bd=flags_dialog(table,bok);entry={'baseline':bm,'chains':{},'pools':{},'copy_controls':{}}
            for pos in ['replace0','add8']:
                copies=[]
                for k in range(7):
                    T=copy.deepcopy(table)
                    for t in T:
                        c=dict(t['cands'][k],slot=0 if pos=='replace0' else 7)
                        if pos=='replace0':t['cands'][0]=c
                        else:t['cands'].append(c)
                    m,_=score(T);copies.append(dict(source_slot=k,**m))
                entry['copy_controls'][pos]=copies
            for mode,cs in chains.items():
                oks=[bool(c['label'][label_key]['ts']) for c in cs];entry['chains'][mode]=metrics(table,oks)
                ft=[i for i,t in enumerate(table) if int(t['tid'])==0];follow=[i for i,t in enumerate(table) if int(t['tid'])>0]
                sg=[(S.exq(c['sql'],t['db']) or {}).get('sig') for c,t in zip(cs,table)];oldsg=[[(S.exq(c['sql'],t['db']) or {}).get('sig') for c in t['cands']] for t in table]
                double=[];same_wrong=[]
                for k in range(7):
                    double.append(sum(not ok and not t['cands'][k]['ok'] for ok,t in zip(oks,table))/len(table))
                    den=sum(not(ok and t['cands'][k]['ok']) for ok,t in zip(oks,table))
                    same_wrong.append(sum(not ok and not t['cands'][k]['ok'] and s==ss[k] and s is not None for ok,t,s,ss in zip(oks,table,sg,oldsg))/max(1,den))
                entry['chains'][mode].update(first_qm=100*sum(oks[i] for i in ft)/len(ft),followup_qm=100*sum(oks[i] for i in follow)/len(follow),mean_double_fault_pct=100*sum(double)/7,mean_wrong_same_union_error_pct=100*sum(same_wrong)/7,new_covered_turns=sum(ok and not any(c['ok'] for c in t['cands']) for ok,t in zip(oks,table)))
                for pos in ['replace0','add8']:
                    T=copy.deepcopy(table)
                    for t,c in zip(T,cs):
                        c=dict(c,slot=0 if pos=='replace0' else 7,ok=c['label'][label_key]['ts'])
                        if pos=='replace0':t['cands'][0]=c
                        else:t['cands'].append(c)
                    m,ok=score(T);di=flags_dialog(T,ok)
                    m.update(delta_qm=m['qm']-bm['qm'],delta_im=m['im']-bm['im'],turn_wins=sum(a and not b for a,b in zip(ok,bok)),turn_losses=sum(b and not a for a,b in zip(ok,bok)),dialogue_wins=sum(di[d] and not bd[d] for d in bd),dialogue_losses=sum(bd[d] and not di[d] for d in bd))
                    entry['pools'][mode+'_'+pos]=m
            dsout['extended' if ext else 'frozen']=entry
        report['datasets'][ds]=dsout
    gates={}
    for pos in ['replace0','add8']:
        good=True;details={}
        for ds,d in report['datasets'].items():
            e=d['frozen'];m=e['pools']['pool_norm_normalized_'+pos]
            controls=[e['pools'][a+'_normalized_'+pos] for a in ['own','pool_raw']]+e['copy_controls'][pos]
            passed=m['delta_qm']>=-1e-8 and m['delta_im']>1e-8 and all(m['qm']>=c['qm']-1e-8 and m['im']>=c['im']-1e-8 for c in controls)
            details[ds]=passed;good&=passed
        gates[pos]=dict(pass_gate=good,datasets=details)
    report['gates']=gates;report['dev_position']='replace0' if gates['replace0']['pass_gate'] else 'add8' if gates['add8']['pass_gate'] else None
    (H/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    return report

def main():
    stream='--stream' in sys.argv
    nses=load_frozen();meta={ds:{(str(t['did']),int(t['tid'])):t for t in ns['BASE']} for ds,ns in nses.items()}
    path=H/'candidate_cache.pkl';cache=pickle.loads(path.read_bytes()) if path.exists() else {}
    with ProcessPoolExecutor(8,initializer=B.init_worker) as pool:
        while True:
            jobs=gather(meta);todo=sorted(jobs-cache.keys(),key=repr)
            for n,(job,result) in enumerate(pool.map(job_worker,todo,chunksize=1),1):
                cache[job]=result
                if n%20==0:save_cache(path,cache)
            save_cache(path,cache)
            complete=all((H/f'status_{ds}.json').exists() and json.loads((H/f'status_{ds}.json').read_text())['state']=='complete' for ds in nses)
            status=dict(state='labeling_without_accuracy' if not complete else 'ready_to_aggregate',completed_sql_labels=len(cache),unknowns=sum(v['error'] is not None for v in cache.values()),generation_complete=complete)
            (H/'evaluation_status.json').write_text(json.dumps(status,indent=2)+'\n');print('LABEL_STATUS',status,flush=True)
            if complete:break
            if not stream:return
            time.sleep(30)
    report=aggregate(nses,cache)
    (H/'evaluation_status.json').write_text(json.dumps(dict(state='complete',gates=report['gates'],dev_position=report['dev_position']),indent=2)+'\n')
    print('FINAL_GATES',report['gates'],flush=True)
if __name__=='__main__':
 try:main()
 except Exception as exc:
  (H/'evaluation_status.json').write_text(json.dumps(dict(state='failed',error=repr(exc)),indent=2)+'\n');raise
