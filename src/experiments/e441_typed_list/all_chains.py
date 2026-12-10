from collections import Counter
from pathlib import Path
import importlib.util
import json
import os
import sys

HERE=Path(__file__).resolve().parent
EXPS=HERE.parent
OUT=HERE/'all_chains'
ROOT=HERE.parents[2]


def read(path):
    return json.loads(path.read_text())


def write(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False))


def generate():
    from typed_state import update
    from collections import defaultdict
    OUT.mkdir(exist_ok=True)
    for ds in ('sparc','cosql'):
        schemas={}
        for meta in read(ROOT/'data'/ds/'tables.json'):
            cols=defaultdict(list)
            for i,c in meta['column_names_original']:
                if i>=0:
                    cols[meta['table_names_original'][i].lower()].append(c)
            schemas[meta['db_id']]=cols
        canonical={(r['did'],r['tid']):r for r in read(EXPS/'e422_observed_exclusion'/f'paired_train_{ds}.json')}
        ends={}
        edits=[]
        counts=Counter()
        for g in map(json.loads,(EXPS/'e392_history_factorial'/f'dialogs_{ds}.jsonl').open()):
            db=g['db']
            last=['']*8
            memories=[None]*8
            for j,t in enumerate(g['turns']):
                chains=t['arms']['independent']['chains']
                q=chains[0]['question']
                assert len(chains)==7 and all(c['question']==q for c in chains)
                row=canonical[g['did'],j]
                assert row['db']==db
                sqls=[c['pred_sql'] for c in chains]+[row['sql']]
                for k,raw in enumerate(sqls):
                    sql,why,mem,anchor=update(q,raw,last[k],memories[k],j,schemas[db],ROOT/'data'/ds/'database'/db/(db+'.sqlite'),True)
                    memories[k]=mem
                    last[k]=sql
                    if k==7:
                        ends[g['did'],j]=dict(did=g['did'],tid=j,db=db,arms=dict(terminal=dict(sql=sql,reason=why)))
                    else:
                        counts[why]+=1
                        if raw!=sql:
                            edits.append(dict(did=g['did'],tid=j,db=db,slot=k,question=q,before=raw,after=sql,reason=why))
        write(OUT/f'candidates_{ds}.json',dict(reasons=counts,changes=edits))
        write(OUT/f'terminal_train_{ds}.json',[ends[k] for k in canonical])


def replay():
    spec=importlib.util.spec_from_file_location('all_slot_replay',EXPS/'e437_sort_contract/select_pool.py')
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m.main(OUT)


def score():
    sys.path.insert(0,str(EXPS/'e434_field_roles'))
    from score_experiments import prepare,comparison,trial
    results={}
    for ds in ('sparc','cosql'):
        ctl=prepare(ds,OUT,'terminal')
        pool=prepare(ds,OUT,'pool')
        detail=[]
        for r in pool:
            cs=r['info'].get('candidate_sql')
            if not cs:
                continue
            labels={a:[trial.labels(('train',ds,r['db'],s,r['gold']))[1]['ts'] for s in group] for a,group in cs.items()}
            detail.append(dict(did=r['did'],tid=r['tid'],db=r['db'],q=r['q'],flags=labels,selected=r['labels']))
        totals=Counter()
        for d in detail:
            a,b=d['flags']['base'],d['flags']['pool']
            totals.update(new_coverage=any(b) and not any(a),lost_coverage=any(a) and not any(b),
                          new_and_submitted=not any(a) and any(b) and d['selected']['pool']['ts'],
                          slot_win=sum(y and not x for x,y in zip(a,b)),slot_loss=sum(x and not y for x,y in zip(a,b)))
        res=dict(pool=comparison(pool,'pool','base'),terminal=comparison(ctl,'terminal','base'),coverage=totals,
                 different_pool_sql=sum(r['choices']['pool']!=r['choices']['base'] for r in pool),
                 different_terminal_sql=sum(r['choices']['terminal']!=r['choices']['base'] for r in ctl),detail=detail)
        results[ds]=res
        print(ds,res['pool']['counts'],res['terminal']['counts'],totals,flush=True)
    write(OUT/'report.json',results)


if __name__=='__main__':
    {'generate':generate,'select':replay,'score':score}[os.environ['LIST_STAGE']]()
