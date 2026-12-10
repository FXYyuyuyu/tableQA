"""Full mirrored train rebase, fixed old histories, one bounded label pool."""
import copy,importlib.util,json,pickle,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
H=Path(__file__).resolve().parent;R=H.parents[2];sys.path[:0]=[str(R),str(R/'src'),str(H.parent/'e364_semantic_beam'),str(H.parent/'e350_normalized_history')]
sp=importlib.util.spec_from_file_location('e383_labels',H.parent/'e350_normalized_history/evaluate.py');E=importlib.util.module_from_spec(sp);sys.modules[sp.name]=E;sp.loader.exec_module(E)
from supplement_em import em_worker
from result_identity import install
install()
sp=importlib.util.spec_from_file_location('e383_contract',H.parent/'e357_contract_select/selector.py');C=importlib.util.module_from_spec(sp);sp.loader.exec_module(C)
def save(n,x):(H/n).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def main():
 save('train_status.json',dict(state='preparing'));nses=E.load_frozen();events=[x for x in json.loads((H/'value_changes.json').read_text()) if x['split']=='train'];by={(x['dataset'],x['did'],x['tid'],x['slot']):x for x in events};jobs={(x['dataset'],x['after'],x['gold'],x['db']) for x in events}
 old=pickle.loads((H.parent/'e363_parser_integrity/label_cache.pkl').read_bytes());cache={};em={}
 for p in [H.parent/'e370_clause_contrast/em_cache.pkl',H.parent/'e381_bound_query_state/em_cache.pkl']:em.update(pickle.loads(p.read_bytes()))
 with ProcessPoolExecutor(8,initializer=E.B.init_worker) as pool:
  for key,res in pool.map(E.job_worker,sorted(jobs),chunksize=1):
   assert not res['error'],res;cache[key]=res
  E.save_cache(H/'candidate_cache.pkl',cache)
  tables={};em_jobs=set()
  for ds,ns in nses.items():
   S=ns['S'];tt={}
   for mode in ['baseline','scoped_values']:
    T=copy.deepcopy(ns['BASE'])
    for t in T:
     for k,c in enumerate(t['cands']):
      lab=old['ex',(ds,c['sql'],t['gold'],t['db'])];assert not lab['error'];c['labels']=dict(ts=bool(c['ok']),ex=bool(lab['value']))
      event=by.get((ds,str(t['did']),int(t['tid']),k)) if mode!='baseline' else None
      if event:
       assert c['raw']==event['before'],(ds,t['did'],t['tid'],k,c['raw'],event['before'])
       p=cache[ds,event['after'],t['gold'],t['db']]['value'];c.update(raw=event['after'],sql=p['sql'],r4=p['r4'],labels=p['labels'][p['sql']]['normal'],ok=p['labels'][p['sql']]['normal']['ts'])
       for sql,val in p['executions'].items():S._E[t['db'],sql]=val
      em_jobs.add((c['sql'],t['gold'],t['db']))
    tt[mode]=T
   tables[ds]=tt
  for key,res in pool.map(em_worker,sorted(em_jobs-em.keys()),chunksize=1):em[key]=res
  assert all(not em[k]['error'] for k in em_jobs);E.save_cache(H/'em_cache.pkl',em)
 report=dict(protocol='S/C frozen train selection proxy; static value repair, original histories',datasets={});candidate_events=[]
 for ds,tt in tables.items():
  S=nses[ds]['S'];out={}
  for mode,T in tt.items():
   for t in T:
    for c in t['cands']:c['labels']['em']=em[c['sql'],t['gold'],t['db']]['value']
   single={str(k):{m:E.metrics(T,[bool(t['cands'][k]['labels'][m]) for t in T]) for m in ['em','ts','ex']} for k in range(7)}
   variants={}
   for name in ['frozen_proxy','typed_select']:
    S.set_ctx(T);selector=C.Selector(S) if name=='typed_select' else None;chosen=[selector.choose(t) if selector else S.select(t,prune=False,use_route=False) for t in T];flags=[bool(c['labels']['ts']) for c in chosen]
    metrics={m:E.metrics(T,[bool(c['labels'][m]) for c in chosen]) for m in ['em','ts','ex']};entry=dict(metrics=metrics,selected_sql=[c['sql'] for c in chosen],ts_flags=flags)
    if mode!='baseline':
     baseline=out['baseline']['selectors'][name];bf=baseline['ts_flags'];bd=E.flags_dialog(T,bf);ad=E.flags_dialog(T,flags)
     entry['ts_changes']=dict(turn_wins=sum(a and not b for a,b in zip(flags,bf)),turn_losses=sum(b and not a for a,b in zip(flags,bf)),dialogue_wins=sum(ad[d] and not bd[d] for d in bd),dialogue_losses=sum(bd[d] and not ad[d] for d in bd))
    variants[name]=entry
   out[mode]=dict(single_candidates=single,selectors=variants,first_all_wrong=[t['did'] for t in T if int(t['tid'])==0 and not any(c['ok'] for c in t['cands'])])
   (H/f'pool_{ds}_{mode}.json').write_text(json.dumps(T,ensure_ascii=False)+'\n')
  for i,t in enumerate(tt['baseline']):
   for k,c in enumerate(t['cands']):
    new=tt['scoped_values'][i]['cands'][k]
    if c['sql']!=new['sql']:candidate_events.append(dict(dataset=ds,did=t['did'],tid=t['tid'],slot=k,before_sql=c['sql'],after_sql=new['sql'],before=c['labels'],after=new['labels']))
  report['datasets'][ds]=out
  print('RESULT',ds,{mode:{sel:v['metrics'] for sel,v in x['selectors'].items()} for mode,x in out.items()},flush=True)
 save('train_report.json',report);save('train_candidate_events.json',candidate_events);save('train_status.json',dict(state='complete',unknowns=0))
if __name__=='__main__':
 try:main()
 except Exception as exc:save('train_status.json',dict(state='failed',error=repr(exc)));raise
