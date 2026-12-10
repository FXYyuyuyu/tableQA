"""Fixed three-generator combination versus matched three-copy controls, S train."""
import copy,importlib.util,json,pickle,sys
from pathlib import Path
H=Path(__file__).resolve().parent.parent;R=H.parents[2]
sys.path[:0]=[str(R),str(R/'src')]
sp=importlib.util.spec_from_file_location('e377_E',R/'src/experiments/e350_normalized_history/evaluate.py');E=importlib.util.module_from_spec(sp);sys.modules[sp.name]=E;sp.loader.exec_module(E)
def main():
 ns=E.load_frozen()['sparc'];S=ns['S'];base=copy.deepcopy(ns['BASE'])
 old=pickle.loads((R/'src/experiments/e363_parser_integrity/label_cache.pkl').read_bytes());em={};caches={};traces={}
 for folder,arms in [('e379_first_joint',['p6_control','p0_control','p0_first','p6_first'])]:
  p=R/'src/experiments'/folder;caches[folder]=pickle.loads((p/'candidate_cache.pkl').read_bytes());em.update(pickle.loads((p/'em_cache.pkl').read_bytes()))
  for a in arms:traces[a]=(folder,{(str(d['did']),int(t['tid'])):t['arms'][a] for d in map(json.loads,(p/'dialogs_sparc.jsonl').read_text().splitlines()) for t in d['turns']})
 for t in base:
  for c in t['cands']:
   x=old['ex',('sparc',c['sql'],t['gold'],t['db'])];assert not x['error'];c['labels']=dict(ts=c['ok'],ex=x['value'],em=em[c['sql'],t['gold'],t['db']]['value'])
 new={}
 for a,(folder,lookup) in traces.items():
  new[a]=[]
  for t in base:
   tr=lookup[str(t['did']),int(t['tid'])];p=caches[folder]['sparc',tr['committed_sql'],t['gold'],t['db']]['value']
   for sql,execution in p['executions'].items():S._E[t['db'],sql]=execution
   lab=dict(p['labels'][p['sql']]['normal'],em=em[p['sql'],t['gold'],t['db']]['value']);new[a].append(dict(sql=p['sql'],raw=tr['committed_sql'],r4=p['r4'],ok=lab['ts'],labels=lab))
 variants={'baseline':[],**{a:[a] for a in new}};out={};bf=None;all_flags={};all_dialogs={}
 for name,arms in variants.items():
  table=copy.deepcopy(base)
  for i,t in enumerate(table):
   for k,a in enumerate(arms):t['cands'].append(dict(new[a][i],slot=7+k))
  S.set_ctx(table);w=[S.select(t,prune=False,use_route=False) for t in table];flags=[c['ok'] for c in w];metrics={m:E.metrics(table,[c['labels'][m] for c in w]) for m in ['em','ts','ex']};df=E.flags_dialog(table,flags)
  if bf is None:bf=flags;bd=df
  out[name]=dict(metrics=metrics,turn_wins=sum(a and not b for a,b in zip(flags,bf)),turn_losses=sum(b and not a for a,b in zip(flags,bf)),dialogue_wins=sum(df[d] and not bd[d] for d in bd),dialogue_losses=sum(bd[d] and not df[d] for d in bd),new_coverage=sum(any(new[a][i]['ok'] for a in arms) and not any(c['ok'] for c in base[i]['cands']) for i in range(len(base))))
  all_flags[name]=flags;all_dialogs[name]=df
  if name!='baseline':
   out[name]['novel_cases']=[dict(did=t['did'],tid=t['tid'],selected_correct=flags[i],selected_slot=w[i]['slot'],whole_dialogue_correct=df[str(t['did'])]) for i,t in enumerate(base) if new[name][i]['ok'] and not any(c['ok'] for c in t['cands'])]
   for case in out[name]['novel_cases']:
    i=next(i for i,t in enumerate(base) if t['did']==case['did'] and t['tid']==case['tid']);t=table[i]
    a=S.exq(new[name][i]['sql'],t['db']);b=S.exq(w[i]['sql'],t['db'])
    case.update(same_original_execution_cluster=bool(a and b and a['sig']==b['sig']),candidate_original_empty=bool(a and a['n']==0),candidate_cluster_size=sum(bool(a and (v:=S.exq(c['sql'],t['db'])) and v['sig']==a['sig']) for c in t['cands']),selected_cluster_size=sum(bool(b and (v:=S.exq(c['sql'],t['db'])) and v['sig']==b['sig']) for c in t['cands']))
 for name in new:
  f=all_flags[name];control=all_flags['p6_control'];di=all_dialogs[name];cd=all_dialogs['p6_control'];out[name]['versus_lex']=dict(turn_wins=sum(a and not b for a,b in zip(f,control)),turn_losses=sum(b and not a for a,b in zip(f,control)),dialogue_wins=[d for d in cd if di[d] and not cd[d]],dialogue_losses=[d for d in cd if cd[d] and not di[d]])
 for name in new:
  f=all_flags[name];ctl=all_flags['p6_control'];out[name]['versus_p6_control_by_stage']={label:dict(n=sum(mask),wins=sum(a and not b and use for a,b,use in zip(f,ctl,mask)),losses=sum(b and not a and use for a,b,use in zip(f,ctl,mask))) for label,mask in [('first',[int(t['tid'])==0 for t in base]),('follow',[int(t['tid'])>0 for t in base])]}
 (H/'analysis/add8_selection.json').write_text(json.dumps(out,indent=2)+'\n')
 print(json.dumps({a:{k:v for k,v in x.items() if k in ['versus_lex','novel_cases']} for a,x in out.items()},indent=2))
if __name__=='__main__':main()
