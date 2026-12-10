"""Recount contemporary pool leave-one-out and IM first failures; no generation."""
import copy,importlib.util,json,pickle,sys
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
sys.path[:0]=[str(R),str(R/'src')]
spec=importlib.util.spec_from_file_location('e376_old',R/'src/experiments/e350_normalized_history/evaluate.py');E=importlib.util.module_from_spec(spec);sys.modules[spec.name]=E;spec.loader.exec_module(E)

def main():
 frozen=E.load_frozen();old=pickle.loads((R/'src/experiments/e363_parser_integrity/label_cache.pkl').read_bytes());em=pickle.loads((R/'src/experiments/e370_clause_contrast/em_cache.pkl').read_bytes());out={}
 for ds,ns in frozen.items():
  base=copy.deepcopy(ns['BASE']);S=ns['S']
  for t in base:
   for c in t['cands']:
    ex=old[('ex',(ds,c['sql'],t['gold'],t['db']))];ee=em[(c['sql'],t['gold'],t['db'])];assert not ex['error'] and not ee['error'];c['labels']=dict(ts=c['ok'],ex=ex['value'],em=ee['value'])
  def score(table):
   S.set_ctx(table);w=[S.select(t,prune=False,use_route=False) for t in table]
   return {m:E.metrics(table,[c['labels'][m] for c in w]) for m in ['em','ts','ex']},[c['labels']['ts'] for c in w]
  baseline,flags=score(base);loo=[]
  for k in range(7):
   table=copy.deepcopy(base)
   for t in table:t['cands']=[c for c in t['cands'] if c['slot']!=k]
   m,f=score(table);loo.append(dict(slot=k,metrics=m,turn_wins=sum(a and not b for a,b in zip(f,flags)),turn_losses=sum(b and not a for a,b in zip(f,flags))))
  first=[];seen=set()
  for t,f in zip(base,flags):
   if not f and str(t['did']) not in seen:
    seen.add(str(t['did']));first.append(dict(did=t['did'],tid=t['tid'],pool_has_answer=any(c['ok'] for c in t['cands'])))
  out[ds]=dict(split='train',protocol='normal frozen selection proxy',baseline=baseline,leave_one_out=loo,all_wrong_turns=sum(not any(c['ok'] for c in t['cands']) for t in base),failed_dialogues=len(first),first_failed_at_turn0=sum(int(x['tid'])==0 for x in first),turn0_first_failure_no_answer=sum(int(x['tid'])==0 and not x['pool_has_answer'] for x in first),first_failures=first)
 (H/'pool_audit.json').write_text(json.dumps(out,indent=2)+'\n')
 print(json.dumps({ds:{k:v for k,v in d.items() if k not in ['first_failures','leave_one_out','baseline']} for ds,d in out.items()},indent=2))
if __name__=='__main__':main()
