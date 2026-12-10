#!/usr/bin/env python3
"""Output-repair-only accuracy/error-correlation/coverage accounting, not regenerated-chain scores."""
import json,pickle,copy,math
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
def summarize(ok,sg):
 n=len(ok);pairs=[]
 for a in range(7):
  for b in range(a+1,7):
   ea=[not row[a] for row in ok];eb=[not row[b] for row in ok]
   pa=sum(ea)/n;pb=sum(eb)/n;j=sum(x and y for x,y in zip(ea,eb))/n
   both=sum(x and y for x,y in zip(ea,eb));samewrong=sum(x and y and s[a] is not None and s[a]==s[b] for x,y,s in zip(ea,eb,sg));union=sum(x or y for x,y in zip(ea,eb))
   denom=math.sqrt(pa*(1-pa)*pb*(1-pb))
   pairs.append(dict(double_fault=100*j,error_phi=(j-pa*pb)/denom if denom else None,wrong_same_given_both_wrong_pct=100*samewrong/max(1,both),wrong_same_union_error_pct=100*samewrong/max(1,union)))
 return dict(n=n,per_slot_accuracy=[100*sum(r[k] for r in ok)/n for k in range(7)],mean_individual_accuracy=100*sum(sum(r) for r in ok)/(7*n),coverage=100*sum(any(r) for r in ok)/n,all_wrong_turns=sum(not any(r) for r in ok),pair_mean={k:sum(p[k] for p in pairs)/len(pairs) for k in pairs[0]},unique_correct_per_slot=[sum(row[k] and sum(row)==1 for row in ok) for k in range(7)])
def main():
 cases=list(map(json.loads,(H/'cases.jsonl').read_text().splitlines()));cache=pickle.load(open(H/'work_cache.pkl','rb'));out={}
 for ds in ['sparc','cosql']:
  a=pickle.load(open(R/f'src/experiments/e340_error_targeted/anat_{ds}_train.pkl','rb'));ok=copy.deepcopy(a['OK']);sg=copy.deepcopy(a['SG'])
  for c in cases:
   if c['dataset']!=ds:continue
   ok[c['index']][c['slot']]=cache[('train_label',(ds,c['proposal'],c['gold'],c['db']))]['value']['normal']
   value=cache[('execute',(c['proposal'],c['db']))]['value'];sg[c['index']][c['slot']]=value['sig'] if value else None
  out[ds]=dict(before=summarize(a['OK'],a['SG']),after=summarize(ok,sg))
 (H/'diversity.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
