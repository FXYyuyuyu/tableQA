"""Frozen full-stack SParC dev confirmation; exact baseline assertions retained."""
import copy,importlib.util,json,os,shutil
from pathlib import Path
H=Path(__file__).resolve().parent;D=H/'dev';D.mkdir(exist_ok=True)
os.environ.update(EXPERIMENT_OUT=str(D),EXPERIMENT_MODES='baseline,typed_select,copy_p6,role_links_add8')
if not (D/'work_cache.pkl').exists():shutil.copy2(H.parent/'e383_baseline_interface/dev/work_cache.pkl',D/'work_cache.pkl')
def append_tables(rows,formal,S):
 records={x['did']:x for x in map(json.loads,(H/'dialogs_sparc.jsonl').read_text().splitlines())}
 assert len(records)==422 and sum(len(x['turns']) for x in records.values())==1203
 proxy=copy.deepcopy(rows);core=copy.deepcopy(formal);cp=copy.deepcopy(rows);cc=copy.deepcopy(formal)
 for t,c,p,k in zip(proxy,core,cp,cc):
  d=records[str(t['did'])];tr=d['turns'][int(t['tid'])]['arms']['role_links'];assert d['db']==t['db'] and tr['question']==t['q']
  raw=tr['committed_sql'];_,(sql,r4)=S._prep_one((raw,t['db']))
  for table,rr in [(t,raw),(c,S.rep(raw,t['db']))]:
   candidate=copy.deepcopy(table['cands'][6]);candidate.update(slot=7,raw=rr,sql=sql,r4=r4);table['cands'].append(candidate)
  for table in [p,k]:candidate=copy.deepcopy(table['cands'][6]);candidate['slot']=7;table['cands'].append(candidate)
 return proxy,core,cp,cc

def extra_report(report,data,work):
 from collections import defaultdict
 for ds,d in data.items():
  saved=load_predictions(H.parent/f'e358_select_fullstack/pred_{ds}_typed_select.sql',d['rows'])
  assert d['final']['typed_select']==saved,'e358 mismatch'
  def labels(table,sqls):return [work['label',(ds,s or 'SELECT *',t['gold'],t['db'])]['value'] for t,s in zip(table,sqls)]
  def metrics(table,flags):
   out={}
   for key in ['em','ts','ex']:
    groups=defaultdict(list)
    for t,f in zip(table,flags):groups[str(t['did'])].append(f[key])
    out['QM-'+key.upper()]=100*sum(f[key] for f in flags)/len(flags)
    out['IM-'+key.upper()]=100*sum(all(v) for v in groups.values())/len(groups)
   return out
  table=d['append_core'];single=labels(table,[t['cands'][7]['sql'] for t in table]);novel=[];final=labels(table,d['final']['role_links_add8']);dbs=defaultdict(lambda:dict(new_covered=0,selected_novel=0))
  for i,t in enumerate(table):
   old=[work['label',(ds,c['sql'] or 'SELECT *',t['gold'],t['db'])]['value']['ts'] for c in t['cands'][:7]]
   if single[i]['ts'] and not any(old):
    novel.append(dict(did=t['did'],tid=t['tid'],db=t['db'],sql=t['cands'][7]['sql'],final_correct=final[i]['ts']))
    dbs[t['db']]['new_covered']+=1;dbs[t['db']]['selected_novel']+=int(final[i]['ts'])
  out=report['datasets'][ds];out['single_role_links']=dict(metrics=metrics(table,single))
  report['coverage']=dict(new_covered_turns=len(novel),final_correct_novel=sum(x['final_correct'] for x in novel),cases=novel,by_db=dict(dbs))
  for control in ['typed_select','copy_p6']:
   base=labels(table,d['final'][control]);groups=defaultdict(lambda:[True,True])
   for t,b,f in zip(table,base,final):groups[str(t['did'])][0]&=b['ts'];groups[str(t['did'])][1]&=f['ts']
   out['role_links_add8']['vs_'+control]=dict(delta={k:v-out[control]['metrics'][k] for k,v in out['role_links_add8']['metrics'].items()},turn_wins=sum(f['ts'] and not b['ts'] for b,f in zip(base,final)),turn_losses=sum(b['ts'] and not f['ts'] for b,f in zip(base,final)),dialogue_wins=sum(f and not b for b,f in groups.values()),dialogue_losses=sum(b and not f for b,f in groups.values()))
 report.update(split='dev',dataset='sparc',protocol='e389_frozen_e386_fullstack',unknowns=0)
s=(H.parent/'e345_dev_fullstack/run.py').read_text()
def patch(a,b):
 global s
 assert a in s,a
 s=s.replace(a,b)
patch('ROOT=HERE.parents[2]','ROOT=HERE.parents[3]')
patch("for ds,tag in [('sparc','s'),('cosql','c')]:","for ds,tag in [('sparc','s')]:")
patch('        tables=[rows,formal]',"""        ap,ac,cp,cc=append_tables(rows,formal,S)
        data[ds].update(append_proxy=ap,append_core=ac,copy_proxy=cp,copy_core=cc)
        tables=[rows,formal,ap,ac,cp,cc]""")
patch("                if mode=='binary_signature':","""                if mode in ['copy_p6','role_links_add8']:
                    prefix='copy' if mode=='copy_p6' else 'append'
                    table=copy.deepcopy(d[prefix+'_proxy']);core=copy.deepcopy(d[prefix+'_core'])
                if mode=='binary_signature':""")
patch('                plan=[]',"""                if mode!='baseline':
                    spec=importlib.util.spec_from_file_location('contract_selector',ROOT/'src/experiments/e357_contract_select/selector.py')
                    sm=importlib.util.module_from_spec(spec);spec.loader.exec_module(sm)
                    ps=sm.Selector(S);cs=sm.Selector(S)
                plan=[]""")
patch('info={};ch=S.select(t,prune=False,use_route=False,info=info)',"info={};ch=ps.choose(t,info=info) if mode!='baseline' else S.select(t,prune=False,use_route=False,info=info)")
patch('core_ch=S.select(core[i],prune=False,use_route=False)',"core_ch=cs.choose(core[i]) if mode!='baseline' else S.select(core[i],prune=False,use_route=False)")
patch("        run_jobs(labels,'official_six_metrics')","""        for ds,d in data.items():
            for t in d['append_core']:
                for c in t['cands']:labels.add(('label',(ds,c['sql'] or 'SELECT *',t['gold'],t['db'])))
        run_jobs(labels,'official_six_metrics')""")
patch("    (HERE/'report.json').write_text", "    extra_report(report,data,work)\n    (HERE/'report.json').write_text")
(D/'expanded_evaluator.txt').write_text(s)
exec(compile(s,str(H/'expanded_evaluator.py'),'exec'),globals())
