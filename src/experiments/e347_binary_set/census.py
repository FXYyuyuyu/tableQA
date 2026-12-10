#!/usr/bin/env python3
import json
import os
import pickle
import sys
from collections import Counter,defaultdict
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
os.chdir(ROOT)
sys.path[:0]=[str(ROOT/'src'),str(ROOT)]
from mtsql.common import bootstrap_paths
bootstrap_paths()
from propose import structural,prove


def main():
    out={};cases=[]
    for ds in ['sparc','cosql']:
        a=pickle.load(open(ROOT/f'src/experiments/e340_error_targeted/anat_{ds}_train.pkl','rb'))
        grouped=defaultdict(list);stats=Counter()
        for i,t in enumerate(a['turns']):grouped[str(t['did'])].append(i)
        for did,ids in grouped.items():
            history=[]
            for i in sorted(ids,key=lambda i:a['turns'][i]['tid']):
                t=a['turns'][i];history.append(t['q']);context=' '.join(history)
                memo={}
                for k,sql in enumerate(t['sqls']):
                    if a['SG'][i][k] is None:continue
                    p=structural(sql,t['db'],context)
                    if not p:continue
                    stats['structural_candidates']+=1
                    if sql not in memo:memo[sql]=prove(sql,p,t['db'],i,t['sqls'])
                    p=memo[sql]
                    if not p:continue
                    stats['proven_candidates']+=1;stats['original_ts_wrong']+=not a['OK'][i][k]
                    cases.append(dict(dataset=ds,index=i,did=did,tid=t['tid'],slot=k,db=t['db'],q=t['q'],history=list(history),
                                      sql=sql,proposal=p['sql'],proof=p['proof'],values=p['values'],gold=t['gold'],old_ok=bool(a['OK'][i][k])))
        out[ds]=dict(stats);print(ds,dict(stats),flush=True)
    (HERE/'census.json').write_text(json.dumps(out,ensure_ascii=False,indent=2))
    (HERE/'cases.jsonl').write_text(''.join(json.dumps(c,ensure_ascii=False)+'\n' for c in cases))


if __name__=='__main__':main()
