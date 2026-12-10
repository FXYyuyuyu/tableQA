#!/usr/bin/env python3
import json,pickle,copy
from pathlib import Path
from collections import Counter
from rule import apply_table
H=Path(__file__).resolve().parent;R=H.parents[2]
def main():
 report={};out=[]
 for ds in ['sparc','cosql']:
  a=pickle.load(open(R/f'src/experiments/e340_error_targeted/anat_{ds}_train.pkl','rb'))
  table=[dict(did=str(t['did']),tid=int(t['tid']),db=t['db'],q=t['q'],cands=[dict(slot=k,sql=s,raw=s) for k,s in enumerate(t['sqls'])]) for t in a['turns']]
  _,proofs=apply_table(table,ds,'frozen_train');stats=Counter()
  for p in proofs:
   stats[p['kind']]+=1;stats['original_wrong']+=not a['OK'][p['index']][p['slot']]
   out.append(dict(dataset=ds,index=p['index'],did=p['did'],tid=p['tid'],slot=p['slot'],db=p['db'],q=p['q'],sql=p['before'],proposal=p['after'],gold=a['turns'][p['index']]['gold'],proof=p['evidence'],kind=p['kind'],entity=p['entity']))
  report[ds]=dict(stats)
 (H/'census.json').write_text(json.dumps(report,indent=2)+'\n');(H/'cases.jsonl').write_text(''.join(json.dumps(c,ensure_ascii=False)+'\n' for c in out));print(report)
if __name__=='__main__':main()
