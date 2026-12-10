#!/usr/bin/env python3
import json,pickle
from pathlib import Path
from collections import defaultdict,Counter
from rule import propose,prove
H=Path(__file__).resolve().parent;R=H.parents[2]
def main():
    report={};out=[]
    for ds in ['sparc','cosql']:
        a=pickle.loads((R/f'src/experiments/e340_error_targeted/anat_{ds}_train.pkl').read_bytes());prev={};qs={};stats=Counter()
        for i,t in enumerate(a['turns']):
            d=str(t['did'])
            for k,s in enumerate(t['sqls']):
                if (d,k) not in prev or a['SG'][i][k] is None:continue
                p=propose(s,prev[(d,k)],t['db'],t['q'],qs[d])
                if not p:continue
                stats['structural_candidates']+=1;p=prove(s,p,t['db'],i,list(t['sqls']))
                if p:
                    stats['proven_candidates']+=1;stats['original_wrong']+=not a['OK'][i][k]
                    out.append(dict(dataset=ds,index=i,did=d,tid=int(t['tid']),slot=k,db=t['db'],q=t['q'],sql=s,proposal=p['sql'],gold=t['gold'],proof=p['proof']))
            for k,s in enumerate(t['sqls']):prev[(d,k)]=s
            qs[d]=t['q']
        report[ds]=dict(stats)
    (H/'census.json').write_text(json.dumps(report,indent=2)+'\n');(H/'cases.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in out));print(report)
if __name__=='__main__':main()
