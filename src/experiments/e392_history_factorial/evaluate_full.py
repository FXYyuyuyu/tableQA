"""One bounded label pool; evaluate full freshly generated train histories only."""
import copy,importlib.util,json,pickle,sys
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
H=Path(__file__).resolve().parent;R=H.parents[2];sys.path[:0]=[str(R),str(R/'src')];sys.argv=['labels','sparc']
sp=importlib.util.spec_from_file_location('bounded_e392',H.parent/'e387_role_decision/evaluate.py');V=importlib.util.module_from_spec(sp);sys.modules[sp.name]=V;sp.loader.exec_module(V)
E=V.E
MODES=['independent','shared_all','block_prev','sql_prev','gated_sql_prev']
def main():
 rows={};base={};jobs=set()
 for ds in ['sparc','cosql']:
  assert json.loads((H/f'generation_status_{ds}.json').read_text())['state']=='complete'
  rows[ds]={d['did']:d for d in map(json.loads,(H/f'dialogs_{ds}.jsonl').read_text().splitlines())}
  base[ds]=json.loads((H.parent/f'e383_baseline_interface/pool_{ds}_scoped_values.json').read_text())
  assert len(rows[ds])==(420 if ds=='sparc' else 600)
  for t in base[ds]:
   d=rows[ds][str(t['did'])];turn=d['turns'][t['tid']];assert d['db']==t['db']
   for m in MODES:
    for c in turn['arms'][m]['chains']:assert c['question']==t['q'];jobs.add((ds,c['pred_sql'],t['gold'],t['db']))
 cache=pickle.loads((H/'candidate_cache.pkl').read_bytes()) if (H/'candidate_cache.pkl').exists() else pickle.loads((H.parent/'e387_role_decision/candidate_cache.pkl').read_bytes())
 em=pickle.loads((H.parent/'e387_role_decision/em_cache.pkl').read_bytes())
 with ProcessPoolExecutor(8,initializer=E.B.init_worker) as pool:
  for n,(key,v) in enumerate(pool.map(E.job_worker,sorted(jobs-cache.keys()),chunksize=1),1):
   cache[key]=v
   if n%100==0:E.save_cache(H/'candidate_cache.pkl',cache)
  E.save_cache(H/'candidate_cache.pkl',cache);assert all(not cache[k]['error'] for k in jobs),'unknown TS/EX; no metrics'
  ejobs={(cache[k]['value']['sql'],k[2],k[3]) for k in jobs}
  for key,v in pool.map(V.em_worker,sorted(ejobs-em.keys()),chunksize=1):em[key]=v
  assert all(not em[k]['error'] for k in ejobs),'unknown EM';E.save_cache(H/'em_cache.pkl',em)
 nses=E.load_frozen();report=dict(split='train',protocol='fresh_histories_frozen_e358_selection_proxy; not full dev stack',datasets={},unknowns=0)
 for ds,old in base.items():
  S=nses[ds]['S'];flags={};dsout={}
  for m in MODES:
   table=copy.deepcopy(old);by_chain=[[] for _ in range(7)];interventions=0
   for t in table:
    arm=rows[ds][str(t['did'])]['turns'][t['tid']]['arms'][m];t['cands']=[]
    for k,tr in enumerate(arm['chains']):
     p=cache[ds,tr['pred_sql'],t['gold'],t['db']]['value'];sql=p['sql']
     for s,e in p['executions'].items():S._E[(t['db'],s)]=e
     lab=dict(p['labels'][sql]['normal'],em=em[sql,t['gold'],t['db']]['value']);by_chain[k].append(lab);interventions+=tr['history_intervened']
     t['cands'].append(dict(slot=k,raw=tr['pred_sql'],sql=sql,r4=p['r4'],labels=lab,ok=lab['ts']))
   S.set_ctx(table);selector=V.C.Selector(S);selected=[selector.choose(t) for t in table];f=[c['labels'] for c in selected];flags[m]=f
   metrics=lambda fs:{key:E.metrics(table,[x[key] for x in fs]) for key in ['em','ts','ex']}
   dsout[m]=dict(pool=metrics(f),chains=[metrics(fs) for fs in by_chain],oracle=E.metrics(table,[any(c['ok'] for c in t['cands']) for t in table]),interventions=interventions,empty_sql=sum(not c['sql'] for t in table for c in t['cands']))
   (H/f'selected_{ds}_{m}.json').write_text(json.dumps([dict(did=t['did'],tid=t['tid'],slot=c['slot'],sql=c['sql'],labels=c['labels']) for t,c in zip(table,selected)],ensure_ascii=False))
  for m in MODES[1:]:
   f,b=flags[m],flags['independent'];di=E.flags_dialog(old,[x['ts'] for x in f]);db=E.flags_dialog(old,[x['ts'] for x in b]);dsout[m]['vs_fresh_independent']=dict(turn_wins=sum(x['ts'] and not y['ts'] for x,y in zip(f,b)),turn_losses=sum(y['ts'] and not x['ts'] for x,y in zip(f,b)),dialogue_wins=sum(di[d] and not db[d] for d in di),dialogue_losses=sum(db[d] and not di[d] for d in di))
  report['datasets'][ds]=dsout
 (H/'train_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
 print('COMPLETE',flush=True)
if __name__=='__main__':main()
