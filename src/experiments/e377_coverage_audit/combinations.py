"""Fixed three-generator combination versus matched three-copy controls, S train."""
import copy,importlib.util,json,pickle,sys
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
sys.path[:0]=[str(R),str(R/'src')]
sp=importlib.util.spec_from_file_location('e377_E',R/'src/experiments/e350_normalized_history/evaluate.py');E=importlib.util.module_from_spec(sp);sys.modules[sp.name]=E;sp.loader.exec_module(E)
def main():
 ns=E.load_frozen()['sparc'];S=ns['S'];base=copy.deepcopy(ns['BASE'])
 old=pickle.loads((R/'src/experiments/e363_parser_integrity/label_cache.pkl').read_bytes());em={};caches={};traces={}
 for folder,arms in [('e370_clause_contrast',['single_contrast']),('e376_chainrw_retrieval',['lex_control','semantic_rw'])]:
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
 variants={'baseline':[],**{a:[a] for a in new},'three_distinct':list(new),**{'three_copies_'+a:[a]*3 for a in new}};out={};bf=None
 for name,arms in variants.items():
  table=copy.deepcopy(base)
  for i,t in enumerate(table):
   for k,a in enumerate(arms):t['cands'].append(dict(new[a][i],slot=7+k))
  S.set_ctx(table);w=[S.select(t,prune=False,use_route=False) for t in table];flags=[c['ok'] for c in w];metrics={m:E.metrics(table,[c['labels'][m] for c in w]) for m in ['em','ts','ex']};df=E.flags_dialog(table,flags)
  if bf is None:bf=flags;bd=df
  out[name]=dict(metrics=metrics,turn_wins=sum(a and not b for a,b in zip(flags,bf)),turn_losses=sum(b and not a for a,b in zip(flags,bf)),dialogue_wins=sum(df[d] and not bd[d] for d in bd),dialogue_losses=sum(bd[d] and not df[d] for d in bd),new_coverage=sum(any(new[a][i]['ok'] for a in arms) and not any(c['ok'] for c in base[i]['cands']) for i in range(len(base))))
  if name in ['semantic_rw','three_distinct']:
   out[name]['novel_cases']=[dict(did=t['did'],tid=t['tid'],selected_correct=flags[i],selected_slot=w[i]['slot'],whole_dialogue_correct=df[str(t['did'])]) for i,t in enumerate(base) if new['semantic_rw'][i]['ok'] and not any(c['ok'] for c in t['cands'])]
 (H/'combinations.json').write_text(json.dumps(out,indent=2)+'\n')
 lines=['# 固定候选组合：SParC train 冻结选择代理','','|方案|QM-EM|QM-TS|QM-EX|IM-EM|IM-TS|IM-EX|轮赢/输|段赢/输|新覆盖|','|---|---:|---:|---:|---:|---:|---:|---|---|---:|']
 for name,x in out.items():lines.append('|'+name+'|'+'|'.join(f'{x["metrics"][k][j]:.4f}' for j in ['qm','im'] for k in ['em','ts','ex'])+f'|{x["turn_wins"]}/{x["turn_losses"]}|{x["dialogue_wins"]}/{x["dialogue_losses"]}|{x["new_coverage"]}|')
 (H/'COMBINATIONS.md').write_text('\n'.join(lines)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
