"""Cache-only complete-context reconstruction and observation-stratified audit."""
import collections,contextlib,copy,hashlib,importlib.util,json,pickle,sqlite3,sys
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];P=R/'src/experiments/e370_clause_contrast'
sys.path[:0]=[str(R),str(R/'src')]

def load(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m

def save(name,value):(H/name).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
def schema(db):
 con=sqlite3.connect(f'file:{R}/data/sparc/database/{db}/{db}.sqlite?mode=ro',uri=True)
 try:return '\n'.join(x[0]+';' for x in con.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name") if x[0])
 finally:con.close()

def main():
 with (H/'frozen_import.log').open('w') as f,contextlib.redirect_stdout(f):
  M=load('e372_original_evaluation',P/'evaluate.py');nses=M.E.load_frozen()
 cache=pickle.loads((P/'candidate_cache.pkl').read_bytes());em=pickle.loads((P/'em_cache.pkl').read_bytes());old=pickle.loads((R/'src/experiments/e363_parser_integrity/label_cache.pkl').read_bytes());published=json.loads((P/'report.json').read_text());extra=json.loads((R/'src/experiments/e341_grain_audit/labels_extra_cosql.json').read_text())
 sources={x['case_id']:x for x in map(json.loads,(R/'src/experiments/e368_grounded_reflection/source_vetted/source_cases.jsonl').read_text().splitlines())};support=json.loads((R/'src/experiments/e368_grounded_reflection/source_vetted/source_support.json').read_text())['proofs']
 pairs=[];observations=[];report={'definition':'complete-context frozen train proxy; observational strata, not causal estimates','datasets':{}}
 for ds,ns in nses.items():
  base=ns['BASE'];S=ns['S'];raw=list(map(json.loads,(P/f'dialogs_{ds}.jsonl').read_text().splitlines()));look={(str(d['did']),t['tid']):t for d in raw for t in d['turns']};history={};before={};hit={};sourceid={};previous=collections.defaultdict(list)
  for t in base:
   key=(str(t['did']),int(t['tid']));arms=look[key]['arms'];ids=[[v.get('resource_case') for v in arms[a]['requests']] for a in ['positive_only','single_contrast','pool_contrast']];assert ids[0]==ids[1]==ids[2] and len(set(ids[0]))==1
   cid=ids[0][0];sourceid[key]=cid;hit[key]=bool(cid);before[key]=any(hit[(key[0],i)] for i in range(key[1]));history[key]=list(previous[key[0]]);previous[key[0]].append(t['q'])
   if not cid and not before[key]:assert len({arms[a]['response'] for a in M.MODES})==1,'Unexposed response differs'
   if cid:
    s=sources[cid];assert s['db']!=t['db'];pairs.append(dict(pair_id=hashlib.sha256(json.dumps([ds,*key]).encode()).hexdigest()[:16],dataset=ds,did=key[0],tid=key[1],target_db=t['db'],target_question=t['q'],target_previous_questions=history[key],target_schema=schema(t['db']),target_original_proposals=[c['sql'] for c in t['cands']],source_case_id=cid,source_family=s['source_family'],source_db=s['db'],source_question=s['q'],source_previous_questions=s['previous_questions'],source_schema=s['schema'],source_reference_sql=s['gold'],source_wrong_sql=s['winner'],source_support=support[cid]['proof']))
  dsout={};packets={a:[] for a in M.MODES}
  for t in base:
   for a in M.MODES:
    tr=look[(str(t['did']),int(t['tid']))]['arms'][a];p=cache[(ds,tr['committed_sql'],t['gold'],t['db'])];assert p['error'] is None;packets[a].append(p['value'])
    for sql,execution in p['value']['executions'].items():S._E[(t['db'],sql)]=execution
  for protocol in (['normal','extended'] if ds=='cosql' else ['normal']):
   table=copy.deepcopy(base)
   for t in table:
    for c in t['cands']:
     ex=old[('ex',(ds,c['sql'],t['gold'],t['db']))];assert ex['error'] is None;ts=bool(c['ok'])
     if protocol=='extended' and ts and (R/'src/experiments/e341_grain_audit/suite_cosql_extra_v1'/t['db']).exists():
      lab=extra['\x1f'.join((c['sql'],t['gold'],t['db']))];assert not lab['error'];ts=bool(lab['ok'])
     c['labels']=dict(ts=ts,ex=bool(ex['value']),em=em[(c['sql'],t['gold'],t['db'])]['value']);c['ok']=ts
   S.set_ctx(table);baseline=[S.select(t,prune=False,use_route=False) for t in table];pool={};single={}
   for a,ps in packets.items():
    single[a]=[dict(sql=p['sql'],raw=p['sql'],r4=p['r4'],labels=dict(p['labels'][p['sql']][protocol],em=em[(p['sql'],t['gold'],t['db'])]['value']),slot=7) for t,p in zip(table,ps)]
    expanded=copy.deepcopy(table)
    for t,c in zip(expanded,single[a]):t['cands'].append(dict(c,ok=c['labels']['ts']))
    S.set_ctx(expanded);pool[a]=[S.select(t,prune=False,use_route=False) for t in expanded]
   def metrics(indices,cs,dialogue=False):
    subset=[table[i] for i in indices];return {m:M.E.metrics(subset,[bool(cs[i]['labels'][m]) for i in indices]) if dialogue else dict(qm=100*sum(bool(cs[i]['labels'][m]) for i in indices)/len(indices),n=len(indices)) for m in ['em','ts','ex']} if indices else None
   for a in M.MODES:
    for m in ['em','ts','ex']:
     for field in ['qm','im']:
      assert abs(metrics(range(len(table)),pool[a],True)[m][field]-published['datasets'][ds][protocol]['pools'][a+'_add8']['metrics'][m][field])<1e-9
   keys=[(str(t['did']),int(t['tid'])) for t in table];groups={'current_hit':[i for i,k in enumerate(keys) if hit[k]],'current_no_hit':[i for i,k in enumerate(keys) if not hit[k]],'no_hit_after_prior_hit':[i for i,k in enumerate(keys) if not hit[k] and before[k]],'never_yet_hit':[i for i,k in enumerate(keys) if not hit[k] and not before[k]]};ever={d:any(hit[k] for k in keys if k[0]==d) for d,_ in keys};dialoggroups={'dialogue_ever_hit':[i for i,k in enumerate(keys) if ever[k[0]]],'dialogue_never_hit':[i for i,k in enumerate(keys) if not ever[k[0]]]}
   def summarize(indices,dialogue=False):
    out=dict(n=len(indices),baseline=metrics(indices,baseline,dialogue),single={},add8={})
    for a in M.MODES:
     wins=[i for i in indices if pool[a][i]['labels']['ts'] and not baseline[i]['labels']['ts']];losses=[i for i in indices if baseline[i]['labels']['ts'] and not pool[a][i]['labels']['ts']];new=[i for i in indices if single[a][i]['labels']['ts'] and not any(c['ok'] for c in table[i]['cands'])]
     out['single'][a]=dict(metrics=metrics(indices,single[a],dialogue),new_covered_turns=len(new),new_covered_keys=[list(keys[i]) for i in new]);out['add8'][a]=dict(metrics=metrics(indices,pool[a],dialogue),turn_wins=len(wins),turn_losses=len(losses))
     if dialogue and indices:
      b=M.E.flags_dialog([table[i] for i in indices],[bool(baseline[i]['labels']['ts']) for i in indices]);p=M.E.flags_dialog([table[i] for i in indices],[bool(pool[a][i]['labels']['ts']) for i in indices]);out['add8'][a].update(dialogue_wins=sum(p[d] and not b[d] for d in b),dialogue_losses=sum(b[d] and not p[d] for d in b))
    return out
   dsout[protocol]=dict(turn_groups={name:summarize(ids) for name,ids in groups.items()},dialogue_groups={name:summarize(ids,True) for name,ids in dialoggroups.items()},source_frequencies=dict(collections.Counter(sourceid[k] for k in keys if hit[k])))
   for i,t in enumerate(table):
    k=keys[i];observations.append(dict(dataset=ds,protocol=protocol,did=k[0],tid=k[1],db=t['db'],q=t['q'],gold=t['gold'],source_case_id=sourceid[k],current_hit=hit[k],earlier_hit=before[k],original_pool_all_wrong=not any(c['ok'] for c in t['cands']),baseline_sql=baseline[i]['sql'],baseline_labels=baseline[i]['labels'],single={a:dict(sql=single[a][i]['sql'],labels=single[a][i]['labels']) for a in M.MODES},add8={a:dict(sql=pool[a][i]['sql'],labels=pool[a][i]['labels']) for a in M.MODES}))
  report['datasets'][ds]=dsout
 assert collections.Counter(x['dataset'] for x in pairs)=={'sparc':324,'cosql':432}
 for name,rows in [('blind_pairs.jsonl',pairs),('outcomes.jsonl',observations)]:(H/name).write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rows))
 save('report.json',report);save('setup_manifest.json',dict(target_gold_in_blind_pairs=False,pairs=len(pairs),all_original_add8_metrics_reproduced=True,files={str(p.relative_to(R)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [H/'PREREG.md',H/'analyze.py',H/'blind_pairs.jsonl',H/'outcomes.jsonl',P/'report.json',P/'candidate_cache.pkl']}));print(json.dumps({ds:{g:len(v['source_frequencies']) for g,v in out.items()} for ds,out in report['datasets'].items()}))
if __name__=='__main__':main()
