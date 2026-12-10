"""Insert one fixed new candidate; reproduce e358 and its complete submission stack."""
import copy,json,os,pickle,shutil,signal,subprocess,sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
R=Path(__file__).resolve().parents[3];sys.path[:0]=[str(R),str(R/'src'),str(R/'src/experiments/e350_normalized_history')]
import evaluate as E
ARMS=['legacy_single','relevant_single','grounded_single','grounded_pool_hidden']

def prepare(job):
    import sel as S
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('prepare180s')));signal.alarm(180)
    try:
        raw,db=job;_,(sql,r4)=S._prep_one(job);return job,dict(sql=sql,raw=raw,r4=r4,ok=False)
    finally:signal.alarm(0)

def main():
    global EXTRA,POSITION,SELECTED_ARM
    H=Path(sys.argv[1]).resolve();POSITION=sys.argv[2];SELECTED_ARM=sys.argv[3];os.chdir(R);jobs=set();source_data={}
    for ds,tag in [('sparc','s'),('cosql','c')]:
        rows=json.loads((R/f'src/experiments/e273_select_train/cache_dev_e335ng_{tag}.json').read_text());trace={(str(d['did']),t['tid']):t for d in map(json.loads,(H/f'dialogs_{ds}.jsonl').read_text().splitlines()) for t in d['turns']};assert len(trace)==len(rows);source_data[ds]=(rows,trace)
        for t in rows:
            for arm in ARMS:
                x=trace[(str(t['did']),int(t['tid']))]['arms'][arm];assert x['question']==t['q'] and x['response'].strip();jobs.add((x['committed_sql'],t['db']))
    p=H/'prepare_cache.pkl';prepared=pickle.loads(p.read_bytes()) if p.exists() else {}
    with ProcessPoolExecutor(8,initializer=E.B.init_worker) as pool:
        for key,value in pool.map(prepare,sorted(jobs-prepared.keys()),chunksize=1):prepared[key]=value
    p.write_bytes(pickle.dumps(prepared));EXTRA={}
    for ds,(rows,trace) in source_data.items():EXTRA[ds]={a:[dict(prepared[(trace[(str(t['did']),int(t['tid']))]['arms'][a]['committed_sql'],t['db'])]) for t in rows] for a in ARMS}
    os.environ.update(EXPERIMENT_OUT=str(H),EXPERIMENT_MODES='baseline,typed_select,'+','.join(ARMS))
    if not(H/'work_cache.pkl').exists():shutil.copy2(R/'src/experiments/e358_select_fullstack/work_cache.pkl',H/'work_cache.pkl')
    source=(R/'src/experiments/e345_dev_fullstack/run.py').read_text()
    replacements={
        '        tables=[rows,formal]':'''        tables=[rows,formal]
        for arm in ARMS:tables.append([dict(t,cands=[EXTRA[ds][arm][i]]) for i,t in enumerate(rows)])''',
        '                S.set_ctx(table);S.exq=':'''                if mode in ARMS:
                    for layer in [table,core]:
                        for i,t in enumerate(layer):
                            c=EXTRA[ds][mode][i]
                            if POSITION=='add8':t['cands'].append(dict(c,slot=7))
                            else:t['cands'][3]=dict(c,slot=3)
                S.set_ctx(table);S.exq=''',
        '                plan=[]':'''                if mode!='baseline':
                    import importlib.util
                    spec=importlib.util.spec_from_file_location('reflection_contract',ROOT/'src/experiments/e357_contract_select/selector.py')
                    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
                    proxy_selector=mod.Selector(S);core_selector=mod.Selector(S)
                plan=[]''',
        "info={};ch=S.select(t,prune=False,use_route=False,info=info)":"info={};ch=proxy_selector.choose(t,info=info) if mode!='baseline' else S.select(t,prune=False,use_route=False,info=info)",
        "core_ch=S.select(core[i],prune=False,use_route=False)":"core_ch=core_selector.choose(core[i]) if mode!='baseline' else S.select(core[i],prune=False,use_route=False)",
        '        labels=set()':'''        labels=set()
        for ds,d in data.items():
            for i,t in enumerate(d['rows']):
                for arm in ARMS:
                    c=EXTRA[ds][arm][i]
                    if c['sql'].strip():labels.add(('label',(ds,c['sql'],t['gold'],t['db'])))''',
        "    report=dict(protocol='e345_dev_fullstack',datasets={})":'''    for ds in data:
        assert (HERE/f'pred_{ds}_typed_select.sql').read_bytes()==(ROOT/f'src/experiments/e358_select_fullstack/pred_{ds}_typed_select.sql').read_bytes()
    report=dict(protocol='e374_grounded_fullstack',datasets={})'''}
    for before,after in replacements.items():assert source.count(before)==1,before;source=source.replace(before,after)
    globals()['__file__']=str(R/'src/experiments/e345_dev_fullstack/run.py');exec(compile(source,globals()['__file__'],'exec'),globals())
    subprocess.run([sys.executable,str(R/'src/experiments/e345_dev_fullstack/analyze.py'),str(H)],cwd=R,check=True)
    report=json.loads((H/'report.json').read_text());cache=pickle.loads((H/'work_cache.pkl').read_bytes());singles={};checks={};deltas={};fields=['QM-TS','IM-TS','QM-EX','IM-EX']
    for ds,out in report['datasets'].items():
        m=out[SELECTED_ARM]['metrics'];base=out['typed_select']['metrics'];controls=[out[a]['metrics'] for a in ['legacy_single']]
        checks[ds]=all(m[k]>=c[k]-1e-8 for c in [base]+controls for k in fields);deltas[ds]={k:m[k]-base[k] for k in fields};rows,_=source_data[ds];singles[ds]={}
        for arm in ARMS:
            flags=[]
            for i,t in enumerate(rows):
                sql=EXTRA[ds][arm][i]['sql'];gold=' '.join(t['gold'].strip('\t ;').split());flags.append(cache[('label',(ds,sql,gold,t['db']))]['value'] if sql.strip() else dict(em=False,ts=False,ex=False))
            metrics={}
            for k in ['em','ts','ex']:
                groups={}
                for t,f in zip(rows,flags):groups.setdefault(str(t['did']),[]).append(bool(f[k]))
                metrics['QM-'+k.upper()]=100*sum(f[k] for f in flags)/len(flags);metrics['IM-'+k.upper()]=100*sum(all(g) for g in groups.values())/len(groups)
            singles[ds][arm]=metrics
    report['single_candidates']=singles;report['fixed_train_position']=POSITION;report['primary_ts_ex']=dict(pass_gate=all(checks.values()) and sum(d['IM-TS'] for d in deltas.values())>1e-8,datasets=checks,delta_vs_e358=deltas)
    (H/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')

if __name__=='__main__':main()
