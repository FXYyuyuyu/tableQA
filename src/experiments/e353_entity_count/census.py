#!/usr/bin/env python3
import json,pickle
from pathlib import Path
from collections import Counter
from rule import structural,prove
H=Path(__file__).resolve().parent;R=H.parents[2]
def main():
 out=[];report={}
 for ds in ['sparc','cosql']:
  a=pickle.load(open(R/f'src/experiments/e340_error_targeted/anat_{ds}_train.pkl','rb'));stats=Counter()
  for i,t in enumerate(a['turns']):
   for k,s in enumerate(t['sqls']):
    if a['SG'][i][k] is None:continue
    p=structural(s,t['db'],t['q'])
    if not p:continue
    stats['structural_candidates']+=1;p=prove(s,p,t['db'],i,list(t['sqls']))
    if not p:continue
    stats['proven_candidates']+=1;stats['original_wrong']+=not a['OK'][i][k]
    out.append(dict(dataset=ds,index=i,did=str(t['did']),tid=int(t['tid']),slot=k,db=t['db'],q=t['q'],sql=s,proposal=p['sql'],gold=t['gold'],proof=p['proof'],entity=p['entity'],key=p['key']))
  report[ds]=dict(stats)
 (H/'census.json').write_text(json.dumps(report,indent=2)+'\n');(H/'cases.jsonl').write_text(''.join(json.dumps(c,ensure_ascii=False)+'\n' for c in out));print(report)
if __name__=='__main__':main()
