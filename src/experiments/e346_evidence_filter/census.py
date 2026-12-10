#!/usr/bin/env python3
import json
import pickle
from collections import Counter,defaultdict
from pathlib import Path
from rules import propose

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
FAMILIES=['null_poison','text_year','substring','sort_scope','shadowed_fk','literal_swap']


def main():
    output={};cases=[]
    for ds in ['sparc','cosql']:
        a=pickle.load(open(ROOT/f'src/experiments/e340_error_targeted/anat_{ds}_train.pkl','rb'))
        bydid=defaultdict(list)
        for i,t in enumerate(a['turns']):bydid[str(t['did'])].append(i)
        stats={f:Counter() for f in FAMILIES}
        for did,ids in bydid.items():
            ids.sort(key=lambda i:int(a['turns'][i]['tid']));history=[];previous=['']*7
            for i in ids:
                t=a['turns'][i];tid=int(t['tid'])
                for k,sql in enumerate(t['sqls']):
                    if a['SG'][i][k] is None:continue # Existing execution rejection already covers it.
                    pp=propose(sql,t['db'],t['q'],tid,previous[k],history)
                    for family,p in pp.items():
                        s=stats[family];s['candidate_triggers']+=1;s['candidate_wrong']+=not a['OK'][i][k]
                        s['in_wrong_winner_cluster']+=not a['WOK'][i] and a['SG'][i][k]==a['w_sig'][i]
                        s['in_correct_winner_cluster']+=a['WOK'][i] and a['SG'][i][k]==a['w_sig'][i]
                        s['first_turn']+=tid==0;s['followup']+=tid>0
                        cases.append(dict(dataset=ds,index=i,did=did,tid=tid,slot=k,db=t['db'],q=t['q'],history=list(history),
                            family=family,sql=sql,proposal=p['sql'],evidence=p['evidence'],candidate_ok=bool(a['OK'][i][k]),
                            selected_ok=bool(a['WOK'][i]),gold=t['gold'],before_rows=p['before_rows'],after_rows=p['after_rows']))
                history.append(t['q']);previous=list(t['sqls'])
        output[ds]={f:dict(stats[f]) for f in FAMILIES}
        print(ds,output[ds],flush=True)
    (HERE/'census.json').write_text(json.dumps(output,ensure_ascii=False,indent=2))
    (HERE/'cases.jsonl').write_text(''.join(json.dumps(c,ensure_ascii=False)+'\n' for c in cases))


if __name__=='__main__':main()
