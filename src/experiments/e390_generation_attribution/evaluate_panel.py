import copy,importlib.util,json,pickle,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
H=Path(__file__).resolve().parent;R=H.parents[2];sys.argv=['labels','sparc'];sys.path[:0]=[str(R),str(R/'src')]
sp=importlib.util.spec_from_file_location('bounded_evaluator',H.parent/'e387_role_decision/evaluate.py');V=importlib.util.module_from_spec(sp);sys.modules[sp.name]=V;sp.loader.exec_module(V)
E=V.E

def main():
 out={d['did']:d for d in map(json.loads,(H/'panel_outputs.jsonl').read_text().splitlines())};assert len(out)==76
 base=json.loads((H.parent/'e383_baseline_interface/pool_sparc_scoped_values.json').read_text());ix=[i for i,t in enumerate(base) if t['tid']==0 and t['did'] in out];assert len(ix)==76
 cache=pickle.loads((H.parent/'e387_role_decision/candidate_cache.pkl').read_bytes());em=pickle.loads((H.parent/'e387_role_decision/em_cache.pkl').read_bytes());jobs=set();modes=['p6_a','p6_b','set_ir','rows_ir']
 for i in ix:
  t=base[i]
  for mode in modes:jobs.add(('sparc',out[t['did']]['arms'][mode]['sql'],t['gold'],t['db']))
 with ProcessPoolExecutor(8,initializer=E.B.init_worker) as pool:
  for key,v in pool.map(E.job_worker,sorted(jobs-cache.keys()),chunksize=1):cache[key]=v
  assert all(not cache[k]['error'] for k in jobs),'unknown labels; no score'
  emjobs={(cache[k]['value']['sql'],k[2],k[3]) for k in jobs}
  for key,v in pool.map(V.em_worker,sorted(emjobs-em.keys()),chunksize=1):em[key]=v
 assert all(not em[k]['error'] for k in emjobs)
 (H/'candidate_cache.pkl').write_bytes(pickle.dumps({k:cache[k] for k in jobs}))
 # Load only SParC frozen selection code, not both datasets.
 sys.argv=['frozen','sparc','train'];ns={'__name__':'frozen_selector'}
 src=(H.parent/'e339_diverse_prompts/div_eval.py').read_text().split('for nm in names:')[0];exec(compile(src,'frozen_selector','exec'),ns);S=ns['S']
 candidates={m:{} for m in modes}
 for i in ix:
  t=base[i]
  for m in modes:
   raw=out[t['did']]['arms'][m]['sql'];p=cache['sparc',raw,t['gold'],t['db']]['value'];sql=p['sql']
   for s,e in p['executions'].items():S._E[(t['db'],s)]=e
   labels=dict(p['labels'][sql]['normal'],em=em[sql,t['gold'],t['db']]['value'])
   candidates[m][i]=dict(slot=7,raw=raw,sql=sql,r4=p['r4'],labels=labels,ok=labels['ts'])
 def score(table):
  S.set_ctx(table);selector=V.C.Selector(S)
  selected=[selector.choose(t) for t in table]
  return [selected[i]['labels'] for i in ix]
 def metrics(flags):return {k:100*sum(f[k] for f in flags)/76 for k in ['em','ts','ex']}
 baseline=score(base);report=dict(dataset='sparc',split='train_fixed_first_turn_panel',n=76,targets=38,controls=38,unknowns=0,baseline=metrics(baseline),chains={},pools={})
 for m in modes:
  flags=[candidates[m][i]['labels'] for i in ix];novel=[dict(did=base[i]['did'],sql=candidates[m][i]['sql']) for i,f in zip(ix,flags) if f['ts'] and not any(c['labels']['ts'] for c in base[i]['cands'])]
  report['chains'][m]=dict(metrics=metrics(flags),new_covered=novel,compile_failures=sum(bool(d['arms'][m]['compile_error']) for d in out.values()),control_correct=sum(f['ts'] for i,f in zip(ix,flags) if any(c['labels']['ts'] for c in base[i]['cands'])))
 for name,arms in [(m,[m]) for m in modes]+[('ir_pair',['set_ir','rows_ir']),('ordinary_pair',['p6_a','p6_b'])]:
  table=copy.deepcopy(base)
  for i in ix:
   for m in arms:
    c=copy.deepcopy(candidates[m][i]);c['slot']=len(table[i]['cands']);table[i]['cands'].append(c)
  flags=score(table)
  report['pools'][name]=dict(metrics=metrics(flags),wins=sum(f['ts'] and not b['ts'] for b,f in zip(baseline,flags)),losses=sum(b['ts'] and not f['ts'] for b,f in zip(baseline,flags)))
 report['ordinary_controls_identical']=sum(out[t['did']]['arms']['p6_a']['sql']==out[t['did']]['arms']['p6_b']['sql'] for t in [base[i] for i in ix])
 (H/'panel_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');print(json.dumps(report,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
