#!/usr/bin/env python3
"""Prepare only new SQLs, then reuse the official full deployment stack."""
import copy,importlib.util,json,os,pickle,shutil,signal,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
R=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(R),str(R/'src'),str(R/'src/experiments/e350_normalized_history')]
import evaluate as E

def prepare(job):
    import sel as S
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('prepare180s')));signal.alarm(180)
    try:
        raw,db=job;_,(sql,r4)=S._prep_one(job);return job,dict(sql=sql,raw=raw,r4=r4,ok=False)
    finally:signal.alarm(0)

def main():
    global H,EXTRA,POSITION
    H=Path(sys.argv[1]).resolve();POSITION=sys.argv[2];os.chdir(R)
    jobs=set();data={}
    for ds,tag in [('sparc','s'),('cosql','c')]:
        rows=json.loads((R/f'src/experiments/e273_select_train/cache_dev_e335ng_{tag}.json').read_text())
        dialogs=list(map(json.loads,(H/f'dialogs_{ds}.jsonl').read_text().splitlines()))
        lookup={(str(d['did']),int(t['tid'])):t for d in dialogs for t in d['turns']}
        assert len(lookup)==len(rows);data[ds]=(rows,lookup)
        for t in rows:
            turn=lookup[(str(t['did']),int(t['tid']))]
            for mode in ['control','semantic']:
                a=turn['arms'][mode];assert a['response'].strip() and a['question']==t['q']
                for track in ['A','B']:jobs.add((a['tracks'][track]['sql'],t['db']))
    path=H/'prepare_cache.pkl';prepared=pickle.load(open(path,'rb')) if path.exists() else {}
    with ProcessPoolExecutor(8,initializer=E.B.init_worker) as pool:
        for j,result in pool.map(prepare,sorted(jobs-prepared.keys()),chunksize=1):prepared[j]=result
    path.write_bytes(pickle.dumps(prepared));EXTRA={}
    for ds,(rows,lookup) in data.items():
        EXTRA[ds]={}
        for mode in ['control_pair','semantic_pair']:
            name=mode.split('_')[0]
            EXTRA[ds][mode]=[[dict(prepared[(lookup[(str(t['did']),int(t['tid']))]['arms'][name]['tracks'][track]['sql'],t['db'])]) for track in ['A','B']] for t in rows]
    os.environ.update(EXPERIMENT_OUT=str(H),EXPERIMENT_MODES='baseline,typed_select,control_pair,semantic_pair')
    if not(H/'work_cache.pkl').exists():shutil.copy2(R/'src/experiments/e358_select_fullstack/work_cache.pkl',H/'work_cache.pkl')
    source=(R/'src/experiments/e345_dev_fullstack/run.py').read_text()
    source=source.replace('        tables=[rows,formal]', '''        tables=[rows,formal]
        for new_mode in ['control_pair','semantic_pair']:
            tables.append([dict(t,cands=EXTRA[ds][new_mode][i]) for i,t in enumerate(rows)])''')
    source=source.replace('                S.set_ctx(table);S.exq=', '''                if mode in ['control_pair','semantic_pair']:
                    for layer in [table,core]:
                        for i,row in enumerate(layer):
                            a,b=EXTRA[ds][mode][i]
                            if POSITION=='append2':row['cands'] += [dict(a,slot=7),dict(b,slot=8)]
                            else:row['cands'][2]=dict(a,slot=2);row['cands'].append(dict(b,slot=7))
                S.set_ctx(table);S.exq=''')
    source=source.replace('                plan=[]', '''                if mode!='baseline':
                    import importlib.util
                    spec=importlib.util.spec_from_file_location('beam_contract_selector',ROOT/'src/experiments/e357_contract_select/selector.py')
                    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
                    proxy_selector=mod.Selector(S);core_selector=mod.Selector(S)
                plan=[]''')
    source=source.replace("info={};ch=S.select(t,prune=False,use_route=False,info=info)","info={};ch=proxy_selector.choose(t,info=info) if mode!='baseline' else S.select(t,prune=False,use_route=False,info=info)")
    source=source.replace("core_ch=S.select(core[i],prune=False,use_route=False)","core_ch=core_selector.choose(core[i]) if mode!='baseline' else S.select(core[i],prune=False,use_route=False)")
    source=source.replace("    report=dict(protocol='e345_dev_fullstack',datasets={})", '''    for ds in data:
        assert (HERE/f'pred_{ds}_typed_select.sql').read_bytes()==(ROOT/f'src/experiments/e358_select_fullstack/pred_{ds}_typed_select.sql').read_bytes()
    report=dict(protocol='e366_semantic_beam_fullstack__TS_EX_primary',datasets={})''')
    source=source.replace('        labels=set()', '''        labels=set()
        for ds,d in data.items():
            for i,t in enumerate(d['rows']):
                for pair_mode in ['control_pair','semantic_pair']:
                    for c in EXTRA[ds][pair_mode][i]:
                        if c['sql'].strip():labels.add(('label',(ds,c['sql'],t['gold'],t['db'])))''')
    # Make worker functions available under the real __main__ module for pickling.
    globals()['__file__']=str(R/'src/experiments/e345_dev_fullstack/run.py')
    exec(compile(source,globals()['__file__'],'exec'),globals())
    subprocess_run=[sys.executable,str(R/'src/experiments/e345_dev_fullstack/analyze.py'),str(H)]
    import subprocess
    subprocess.check_call(subprocess_run,cwd=R)
    report=json.loads((H/'report.json').read_text());cache=pickle.load(open(H/'work_cache.pkl','rb'))
    fields=['QM-TS','IM-TS','QM-EX','IM-EX'];checks={};deltas={};singles={}
    for ds,d in report['datasets'].items():
        sem=d['semantic_pair']['metrics'];base=d['typed_select']['metrics'];control=d['control_pair']['metrics']
        deltas[ds]={k:sem[k]-base[k] for k in fields}
        checks[ds]=all(sem[k]>=base[k]-1e-8 and sem[k]>=control[k]-1e-8 for k in fields)
        rows=data[ds][0];singles[ds]={}
        for mode in ['control_pair','semantic_pair']:
            for k,track in enumerate(['A','B']):
                flags=[]
                for i,t in enumerate(rows):
                    sql=EXTRA[ds][mode][i][k]['sql']
                    gold=' '.join(t['gold'].strip('\t ;').split())
                    flags.append(cache[('label',(ds,sql,gold,t['db']))]['value'] if sql.strip() else dict(em=False,ts=False,ex=False))
                values={}
                for metric in ['em','ts','ex']:
                    groups={}
                    for t,f in zip(rows,flags):groups.setdefault(str(t['did']),[]).append(bool(f[metric]))
                    values['QM-'+metric.upper()]=100*sum(f[metric] for f in flags)/len(flags)
                    values['IM-'+metric.upper()]=100*sum(all(x) for x in groups.values())/len(groups)
                singles[ds][mode+'_'+track]=values
    primary=all(checks.values()) and sum(d['IM-TS'] for d in deltas.values())>1e-8
    report['primary_ts_ex_vs_e358_and_control']=dict(pass_gate=primary,datasets=checks,delta_vs_e358=deltas)
    report['standalone_prepared_candidates']=singles;report['fixed_train_position']=POSITION
    (H/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    text='# e366：双解释候选完整dev验收\n\n同一固定train位置：'+POSITION+'。两集同配置，TS/EX为主，EM辅助；不自动部署。\n\n'
    for ds,d in report['datasets'].items():
        text+='## '+ds+'\n\n| 方式 | QM-TS | IM-TS | QM-EX | IM-EX | QM-EM | IM-EM |\n|---|---:|---:|---:|---:|---:|---:|\n'
        for mode,item in d.items():
            if 'metrics' not in item:continue
            m=item['metrics'];text+='| '+mode+' | '+' | '.join(f'{m[k]:.4f}' for k in fields+['QM-EM','IM-EM'])+' |\n'
        text+='\n单候选（与train相同输出修复准备，未加选择后专用W/H1b）：\n\n| 轨道 | QM-TS | IM-TS | QM-EX | IM-EX |\n|---|---:|---:|---:|---:|\n'
        for mode,m in singles[ds].items():text+='| '+mode+' | '+' | '.join(f'{m[k]:.4f}' for k in fields)+' |\n'
    text+='\n主TS/EX门：'+json.dumps(report['primary_ts_ex_vs_e358_and_control'],ensure_ascii=False)+'。完整六指标、逐SQL标签、按库不确定性见report/flags。不以一次dev结果宣称SOTA。\n'
    (H/'README.md').write_text(text)

if __name__=='__main__':main()
