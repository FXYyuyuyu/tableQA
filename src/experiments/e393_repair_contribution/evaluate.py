"""Fixed frozen dev trajectories; isolate pre-selection repair, preserve final stack."""
import copy,fcntl,importlib.util,json,os,pickle,shutil
from pathlib import Path
from collections import Counter,defaultdict
H=Path(__file__).resolve().parent;R=H.parents[2]
os.environ.update(EXPERIMENT_OUT=str(H),EXPERIMENT_MODES='baseline,typed_select,no_repair,join_value_only')
if not (H/'work_cache.pkl').exists():shutil.copy2(H.parent/'e383_baseline_interface/dev/work_cache.pkl',H/'work_cache.pkl')
RUNS={'sparc':'e316r_e215d_e055fp_lessonfirst e318d_plan1 e316r_e139_edit e316r_e224d_e170_fix e316r_e139_e005 e313d_p5 e316r_e142_chainrw_bankv2'.split(),'cosql':'e316c_e055fp_lesson e318c_plan1 e316c_edit e316c_e170fix e316c_e005 e318c_a7ng e316c_chainrw'.split()}
def bounded_execution_match(db, prediction, gold, plug_value, keep_distinct, progress):
    """Same evaluator database set and comparison, with bounded row reads."""
    from bounded_match import compare_pair
    from eval.exec_eval import postprocess, remove_distinct, replace_cur_year

    assert not plug_value
    prediction, gold = postprocess(prediction), postprocess(gold)
    if not keep_distinct:
        prediction, gold = remove_distinct(prediction), remove_distinct(gold)
    ordered = 'order by' in gold.lower()
    directory = Path(db).parent
    for path in directory.iterdir():
        if '.sqlite' in path.name:
            outcome = compare_pair(path, replace_cur_year(prediction), replace_cur_year(gold), ordered)
            if outcome is not True:
                return 0
    return 1

def variants(rows,formal,ds,S):
 raw_maps=[]
 for run in RUNS[ds]:
  records=list(map(json.loads,(R/f'src/runs/{run}/traces.jsonl').read_text().splitlines()));lookup={(str(t['dialog_id']),int(t['turn_id'])):t for t in records};assert len(records)==len(lookup)==len(rows);raw_maps.append(lookup)
 raw=copy.deepcopy(formal);rep=copy.deepcopy(formal)
 for a,b in zip(raw,rep):
  for k in range(7):
   tr=raw_maps[k][str(a['did']),a['tid']];assert tr['db_id']==a['db'] and tr['question']==a['q']
   sql=tr['pred_sql'] or '';a['cands'][k].update(sql=sql,raw=sql,r4=False);fixed=S.rep(sql,a['db']);b['cands'][k].update(sql=fixed,raw=fixed,r4=False)
 return raw,rep

def extra(report,data,work):
 for ds,d in data.items():
  expected=load_predictions(R/f'src/experiments/e358_select_fullstack/pred_{ds}_typed_select.sql',d['rows']);assert d['final']['typed_select']==expected,'e358 final mismatch'
  detail={};changes=[]
  def lab(t,c):
   p=work['label',(ds,c['sql'] or 'SELECT *',t['gold'],t['db'])];assert not p['error'];return p['value']
  for name,table in [('no_repair',d['raw']),('join_value_only',d['rep']),('frozen_full',d['formal'])]:
   singles=[];uniq=[]
   for k in range(7):
    flags=[lab(t,t['cands'][k]) for t in table];m={}
    for metric in ['em','ts','ex']:
     groups=defaultdict(list)
     for t,f in zip(table,flags):groups[str(t['did'])].append(f[metric])
     m[metric]=dict(qm=100*sum(f[metric] for f in flags)/len(flags),im=100*sum(all(v) for v in groups.values())/len(groups))
    singles.append(m);uniq.append(sum(lab(t,t['cands'][k])['ts'] and sum(lab(t,c)['ts'] for c in t['cands'])==1 for t in table))
   support=Counter(sum(lab(t,c)['ts'] for c in t['cands']) for t in table)
   both_wrong=[]
   for a in range(7):
    for b in range(a+1,7):both_wrong.append(100*sum(not lab(t,t['cands'][a])['ts'] and not lab(t,t['cands'][b])['ts'] for t in table)/len(table))
   detail[name]=dict(single_chains=singles,unique_ts_by_slot=uniq,ts_support_distribution=dict(support),covered_turns=len(table)-support[0],mean_double_fault_pct=sum(both_wrong)/len(both_wrong))
  for raw,fixed in zip(d['raw'],d['formal']):
   for a,b in zip(raw['cands'],fixed['cands']):
    if a['sql']!=b['sql']:changes.append(dict(did=raw['did'],tid=raw['tid'],slot=a['slot'],before=a['sql'],after=b['sql'],before_labels=lab(raw,a),after_labels=lab(fixed,b)))
  for m in ['no_repair','join_value_only']:
   report['datasets'][ds][m]['vs_frozen_full']={k:v-report['datasets'][ds]['typed_select']['metrics'][k] for k,v in report['datasets'][ds][m]['metrics'].items()}
  report['datasets'][ds]['repair_attribution']=detail
  (H/f'candidate_changes_{ds}.json').write_text(json.dumps(changes,ensure_ascii=False,indent=2))
 report['definition']='Frozen dev trajectories; only pre-selection repair ablated. Generation-time parser/value_snap and final submission rewrites retained. No new independent dev validation.'
s=(H.parent/'e345_dev_fullstack/run.py').read_text()
def patch(a,b):
 global s
 assert a in s,a
 s=s.replace(a,b)
patch("    from eval.exec_eval import remove_distinct,postprocess", "    from eval.exec_eval import remove_distinct,postprocess")
patch("EE.eval_exec_match(str(base/db", "bounded_execution_match(str(base/db")
patch("    work=pickle.loads(cache_path.read_bytes()) if cache_path.exists() else {}", """    work=pickle.loads(cache_path.read_bytes()) if cache_path.exists() else {}
    work={k:v for k,v in work.items() if not v['error']}""")
patch('        tables=[rows,formal]',"""        raw,rep=variants(rows,formal,ds,S)
        data[ds].update(raw=raw,rep=rep)
        tables=[rows,formal,raw,rep]""")
patch("                if mode=='binary_signature':","""                if mode in ['no_repair','join_value_only']:
                    table=copy.deepcopy(d['raw' if mode=='no_repair' else 'rep']);core=copy.deepcopy(table)
                if mode=='binary_signature':""")
patch('                plan=[]',"""                if mode!='baseline':
                    spec=importlib.util.spec_from_file_location('contract_selector',ROOT/'src/experiments/e357_contract_select/selector.py')
                    cm=importlib.util.module_from_spec(spec);spec.loader.exec_module(cm)
                    ps=cm.Selector(S);cs=cm.Selector(S)
                plan=[]""")
patch('info={};ch=S.select(t,prune=False,use_route=False,info=info)',"info={};ch=ps.choose(t,info=info) if mode!='baseline' else S.select(t,prune=False,use_route=False,info=info)")
patch('core_ch=S.select(core[i],prune=False,use_route=False)',"core_ch=cs.choose(core[i]) if mode!='baseline' else S.select(core[i],prune=False,use_route=False)")
patch("        run_jobs(labels,'official_six_metrics')","""        for ds,d in data.items():
            for name in ['raw','rep','formal']:
                for t in d[name]:
                    for c in t['cands']:labels.add(('label',(ds,c['sql'] or 'SELECT *',t['gold'],t['db'])))
        run_jobs(labels,'official_six_metrics')""")
patch("    (HERE/'report.json').write_text", "    extra(report,data,work)\n    (HERE/'report.json').write_text")
sys_path = str(H.parent/'e350_normalized_history')
import sys
sys.path.insert(0, sys_path)
(H/'expanded_evaluator.txt').write_text(s)
with (H.parent/'contribution_label_pool.lock').open('a') as pool_lock:
 fcntl.flock(pool_lock,fcntl.LOCK_EX)
 exec(compile(s,str(H/'expanded_evaluator.py'),'exec'),globals())
