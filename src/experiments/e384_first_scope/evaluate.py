"""First-turn QM only, complete frozen sample; bounded TS/EX and EM workers."""
import copy,importlib.util,json,pickle,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
H=Path(__file__).resolve().parent;R=H.parents[2];sys.path[:0]=[str(R),str(R/'src'),str(H.parent/'e364_semantic_beam'),str(H.parent/'e350_normalized_history')]
sp=importlib.util.spec_from_file_location('e384_labels',H.parent/'e350_normalized_history/evaluate.py');E=importlib.util.module_from_spec(sp);sys.modules[sp.name]=E;sp.loader.exec_module(E)
from supplement_em import em_worker
from result_identity import install
install()
sp=importlib.util.spec_from_file_location('e384_contract',H.parent/'e357_contract_select/selector.py');C=importlib.util.module_from_spec(sp);sp.loader.exec_module(C)
MODES=['p6_control','rewrite','scope']
def save(n,x):(H/n).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def qm(cs):return {'QM-'+m.upper():100*sum(c['labels'][m] for c in cs)/len(cs) for m in ['em','ts','ex']}
def main():
 assert json.loads((H/'status_sparc.json').read_text())['state']=='complete'
 ds=list(map(json.loads,(H/'dialogs_sparc.jsonl').read_text().splitlines()));assert len(ds)==420 and len({d['did'] for d in ds})==420
 lookup={d['did']:d for d in ds};full=json.loads((H.parent/'e383_baseline_interface/pool_sparc_scoped_values.json').read_text());T=[t for t in full if t['tid']==0];assert len(T)==420
 jobs=set()
 for t in T:
  d=lookup[str(t['did'])];assert len(d['turns'])==1 and d['db']==t['db'];arms=d['turns'][0]['arms'];assert set(arms)==set(MODES)
  for a in arms.values():assert a['question']==t['q'] and a['turn_id']==0 and a['n_turns']==1;jobs.add(('sparc',a['pred_sql'],t['gold'],t['db']))
 save('evaluation_status.json',dict(state='labelling',total=len(jobs)))
 ns=E.load_frozen()['sparc'];S=ns['S'];cache={};em=pickle.loads((H.parent/'e383_baseline_interface/em_cache.pkl').read_bytes())
 for p in [H.parent/'e381_bound_query_state/candidate_cache.pkl',H.parent/'e383_baseline_interface/candidate_cache.pkl']:
  if p.exists():cache.update(pickle.loads(p.read_bytes()))
 with ProcessPoolExecutor(8,initializer=E.B.init_worker) as pool:
  for key,v in pool.map(E.job_worker,sorted(jobs-cache.keys()),chunksize=1):cache[key]=v
  assert all(not cache[j]['error'] for j in jobs),'Unknown labels; no full score'
  E.save_cache(H/'candidate_cache.pkl',{j:cache[j] for j in jobs})
  ej={(cache[j]['value']['sql'],j[2],j[3]) for j in jobs}
  for key,v in pool.map(em_worker,sorted(ej-em.keys()),chunksize=1):em[key]=v
  assert all(not em[j]['error'] for j in ej);E.save_cache(H/'em_cache.pkl',em)
 chains={};report=dict(dataset='sparc',split='train',scope='all 420 first turns; QM only; no dialogue IM',baseline_source='e383 repaired frozen seven-chain pool',single={},pools={},review_required=[])
 for mode in MODES:
  cs=[]
  for t in T:
   raw=lookup[str(t['did'])]['turns'][0]['arms'][mode]['pred_sql'];p=cache['sparc',raw,t['gold'],t['db']]['value']
   for sql,v in p['executions'].items():S._E[t['db'],sql]=v
   labels=dict(p['labels'][p['sql']]['normal'],em=em[p['sql'],t['gold'],t['db']]['value']);cs.append(dict(slot=7,raw=raw,sql=p['sql'],r4=p['r4'],ok=labels['ts'],labels=labels))
  chains[mode]=cs;new=[t['did'] for t,c in zip(T,cs) if c['ok'] and not any(b['ok'] for b in t['cands'])]
  both=sum(not c['ok'] and not b['ok'] for t,c in zip(T,cs) for b in t['cands']);same=sum(not c['ok'] and not b['ok'] and S.exq(c['sql'],t['db']) is not None and S.exq(c['sql'],t['db'])==S.exq(b['sql'],t['db']) for t,c in zip(T,cs) for b in t['cands'])
  report['single'][mode]=dict(metrics=qm(cs),new_covered_turns=len(new),new_covered_ids=new,both_wrong_candidate_pairs=both,wrong_same_pairs=same,wrong_same_given_both_wrong_pct=100*same/both if both else None,empty_submissions=sum(not lookup[str(t['did'])]['turns'][0]['arms'][mode]['pred_sql'] for t in T))
  for t,c in zip(T,cs):
   if t['did'] in new:report['review_required'].append(dict(mode=mode,did=t['did'],db=t['db'],question=t['q'],gold=t['gold'],sql=c['sql'],labels=c['labels'],semantic_review='pending; not automatically a true semantic breakthrough'))
 originals=json.loads((H.parent/'e383_baseline_interface/train_report.json').read_text())['datasets']['sparc']
 old39=set(originals['baseline']['first_all_wrong']);now38=set(originals['scoped_values']['first_all_wrong']);assert len(old39)==39 and len(now38)==38
 for mode,cs in chains.items():
  report['single'][mode]['coverage_original39']=[t['did'] for t,c in zip(T,cs) if t['did'] in old39 and c['ok']]
  control=chains['p6_control'];report['single'][mode].update(ts_wins_vs_control=sum(c['ok'] and not b['ok'] for c,b in zip(cs,control)),ts_losses_vs_control=sum(b['ok'] and not c['ok'] for c,b in zip(cs,control)))
 for mode in ['baseline','copy_p6']+MODES:
  U=copy.deepcopy(T)
  if mode!='baseline':
   for i,t in enumerate(U):t['cands'].append(dict(copy.deepcopy(t['cands'][6] if mode=='copy_p6' else chains[mode][i]),slot=7))
  S.set_ctx(U);sel=C.Selector(S);chosen=[sel.choose(t) for t in U];flags=[c['ok'] for c in chosen]
  entry=dict(metrics=qm(chosen),selected_new_correct_ids=[t['did'] for t,c in zip(T,chosen) if c['ok'] and t['did'] in now38],selected_sql=[c['sql'] for c in chosen],ts_flags=flags)
  if mode=='baseline':
   expected=originals['scoped_values']['selectors']['typed_select']['ts_flags'];assert flags==[b for t,b in zip(full,expected) if t['tid']==0]
  else:
   bf=report['pools']['baseline']['ts_flags'];entry.update(ts_wins=sum(a and not b for a,b in zip(flags,bf)),ts_losses=sum(b and not a for a,b in zip(flags,bf)))
  report['pools'][mode]=entry
 report['candidate_gate']={m:dict(new_coverage_present=bool(report['single'][m]['new_covered_turns']),semantic_review_required=True,full_history_started=False) for m in ['rewrite','scope']}
 save('report.json',report);save('evaluation_status.json',dict(state='complete',unknowns=0))
 lines=['# e384 SParC train 首轮筛查','', '完整420首轮；QM为首轮准确率。IM未计算，尚未完整生成对话。原始模型历史无追问输入。','', '|类别|方式|QM-EM|QM-TS|QM-EX|','|---|---|---:|---:|---:|']
 for kind,items in [('single',report['single']),('pool',report['pools'])]:
  for mode,x in items.items():lines.append('|'+kind+'|'+mode+'|'+'|'.join(f'{x["metrics"]["QM-"+k]:.4f}' for k in ['EM','TS','EX'])+'|')
 lines+=['','新增覆盖和实际选中：',json.dumps({m:dict(new_covered=x['new_covered_ids'],selected=report['pools'][m]['selected_new_correct_ids']) for m,x in report['single'].items()},ensure_ascii=False),'','TS通过的新覆盖须语义审核，不能自动宣称新候选已验收。完整明细见report.json。']
 (H/'RESULTS_FIRST_TRAIN.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':
 try:main()
 except Exception as exc:save('evaluation_status.json',dict(state='failed',error=repr(exc)));raise
