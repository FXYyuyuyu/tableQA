"""Reproduce both published dev baselines, then add the frozen value repair."""
import copy,hashlib,importlib.util,json,os,shutil
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];D=H/'dev'
os.environ.update(EXPERIMENT_OUT=str(D),EXPERIMENT_MODES='baseline,typed_select,scoped_values,typed_scoped_values')
if not (D/'work_cache.pkl').exists():shutil.copy2(H.parent/'e358_select_fullstack/work_cache.pkl',D/'work_cache.pkl')
CHANGES={(x['dataset'],x['did'],x['tid'],x['slot']):x for x in json.loads((H/'value_changes.json').read_text()) if x['split']=='dev'}
FROZEN_R4={}
def apply_scoped(table,ds,layer,S):
 from uncast import uncast
 for t in table:
  for c in t['cands']:
   e=CHANGES.get((ds,str(t['did']),int(t['tid']),c['slot']))
   if e is None:continue
   if layer=='core':
    raw=S.rep(e['after'],t['db']);key=(raw,t['db']);sql=uncast(FROZEN_R4[ds].get(key,raw));r4=key in FROZEN_R4[ds]
   else:
    raw=e['after'];_,(sql,r4)=S._prep_one((raw,t['db']))
   c.update(sql=sql,raw=raw,r4=r4)
 return table
s=(H.parent/'e345_dev_fullstack/run.py').read_text().replace('ROOT=HERE.parents[2]','ROOT=HERE.parents[3]')
s=s.replace('    rows=copy.deepcopy(meta)','    FROZEN_R4[ds]=r4\n    rows=copy.deepcopy(meta)')
s=s.replace('        tables=[rows,formal]','''        proxy=apply_scoped(copy.deepcopy(rows),ds,'proxy',S)
        core=apply_scoped(copy.deepcopy(formal),ds,'core',S)
        data[ds].update(scoped_proxy=proxy,scoped_core=core)
        tables=[rows,formal,proxy,core]''')
s=s.replace("                if mode=='binary_signature':", "                if mode in ['scoped_values','typed_scoped_values']:\n                    table=copy.deepcopy(d['scoped_proxy']);core=copy.deepcopy(d['scoped_core'])\n                if mode=='binary_signature':")
s=s.replace('                plan=[]','''                if mode in ['typed_select','typed_scoped_values']:
                    spec=importlib.util.spec_from_file_location('contract_selector',ROOT/'src/experiments/e357_contract_select/selector.py')
                    selector_module=importlib.util.module_from_spec(spec);spec.loader.exec_module(selector_module)
                    proxy_selector=selector_module.Selector(S);core_selector=selector_module.Selector(S)
                plan=[]''')
s=s.replace("info={};ch=S.select(t,prune=False,use_route=False,info=info)","info={};ch=proxy_selector.choose(t,info=info) if mode in ['typed_select','typed_scoped_values'] else S.select(t,prune=False,use_route=False,info=info)")
s=s.replace("core_ch=S.select(core[i],prune=False,use_route=False)","core_ch=core_selector.choose(core[i]) if mode in ['typed_select','typed_scoped_values'] else S.select(core[i],prune=False,use_route=False)")
s=s.replace("        run_jobs(labels,'official_six_metrics')",'''        for ds,d in data.items():
            for a,b in [('rows','scoped_proxy'),('formal','scoped_core')]:
                for old,new in zip(d[a],d[b]):
                    for c,n in zip(old['cands'],new['cands']):
                        if c['sql']!=n['sql']:
                            for sql in [c['sql'],n['sql']]:labels.add(('label',(ds,sql or 'SELECT *',old['gold'],old['db'])))
        run_jobs(labels,'official_six_metrics')''')
s=s.replace("    report['strict_improvement']=",'''    candidate_events=[]
    for ds,d in data.items():
        # The current preferred e358 baseline must reproduce exactly too.
        saved=load_predictions(ROOT/f'src/experiments/e358_select_fullstack/pred_{ds}_typed_select.sql',d['rows'])
        assert d['final']['typed_select']==saved, 'e358 baseline mismatch'
        for a,b in [('rows','scoped_proxy'),('formal','scoped_core')]:
            for old,new in zip(d[a],d[b]):
                for c,n in zip(old['cands'],new['cands']):
                    if c['sql']!=n['sql']:
                        before=work['label',(ds,c['sql'] or 'SELECT *',old['gold'],old['db'])]['value']
                        after=work['label',(ds,n['sql'] or 'SELECT *',old['gold'],old['db'])]['value']
                        candidate_events.append(dict(dataset=ds,layer=a,did=old['did'],tid=old['tid'],slot=c['slot'],before_sql=c['sql'],after_sql=n['sql'],before=before,after=after))
    (HERE/'candidate_events.json').write_text(json.dumps(candidate_events,ensure_ascii=False,indent=2)+'\\n')
    report['history']='original frozen trajectories; static output repair, not model regeneration'
    report['strict_improvement']=''')
# Source is archived for review before executing the unchanged official stack.
(D/'expanded_evaluator.txt').write_text(s)
exec(compile(s,str(H.parent/'e345_dev_fullstack/run.py'),'exec'),globals())
