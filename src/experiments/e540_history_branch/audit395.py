"""Attribute observed e395 flips without treating SQL changes as sampling noise."""
from collections import Counter,defaultdict
import json
import pickle
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent/'e392_history_factorial'
sys.path.insert(0,str(HERE.parent/'e532_conditional_receiver'))
from cards import contract, execute

def read(path):
    return json.loads(path.read_text())

def arm_slots(cache,ds,db,gold,traces):
    out=[]
    for t in traces:
        val=cache[ds,t['pred_sql'],gold,db]['value']
        out.append(dict(sql=val['sql'],ts=val['labels'][val['sql']]['normal']['ts'],
                        intervened=t['history_intervened'],history=t['history_input_sha256'],
                        prompts=[r['prompt_sha256'] for r in t['requests']]))
    return out

def features(info):
    return {k:v for k,v in info.items()
            if k in ('sources','joins','where','group','having','projection','order','limit','distinct') and v}

def audit(ds,cache):
    selected={}
    for m in ('independent','sql_prev'):
        d=defaultdict(list)
        for r in read(SOURCE/f'selected_{ds}_{m}.json'):
            d[r['did']].append(r)
        selected[m]=d
    previous={ (r['did'],r['tid']):r for r in read(HERE.parent/f'e383_baseline_interface/pool_{ds}_scoped_values.json')}
    detail=[]
    types=defaultdict(Counter)
    for dialog in map(json.loads,(SOURCE/f'dialogs_{ds}.jsonl').open()):
        did,db=dialog['did'],dialog['db']
        base,new=(selected[m][did] for m in ('independent','sql_prev'))
        win=all(r['labels']['ts'] for r in new)
        lose=all(r['labels']['ts'] for r in base)
        if win==lose:
            continue
        earliest=next(i for i,(a,b) in enumerate(zip(base,new)) if a['sql']!=b['sql'])
        flip=next(i for i,(a,b) in enumerate(zip(base,new)) if a['labels']['ts']!=b['labels']['ts'])
        events=[]
        for tid in sorted({earliest,flip}):
            row=previous[did,tid]
            a,b=(arm_slots(cache,ds,db,row['gold'],dialog['turns'][tid]['arms'][m]['chains'])
                 for m in ('independent','sql_prev'))
            pools=[any(r['ts'] for r in slots) for slots in (a,b)]
            choice=[base[tid],new[tid]]
            classify=('added_coverage' if pools==[False,True] else 'lost_coverage' if pools==[True,False]
                      else 'pool_had_answer_both' if all(pools) else 'pool_without_answer')
            donors=[]
            raw=dialog['turns'][tid-1]['arms']['sql_prev']['chains'] if tid else []
            if tid:
                clusters=defaultdict(list)
                for j,node in enumerate(raw):
                    sig=execute(ds,db,node['pred_sql'])[1]
                    if sig is not None:clusters[sig].append(j)
                leader=max(clusters.values(),key=lambda v:(len(v),-v[0]))[0] if clusters else None
                if leader is not None:
                    supplied=features(contract(raw[leader]['pred_sql']))
                    for j,(x,y) in enumerate(zip(a,b)):
                        if not y['intervened'] or x['ts']==y['ts']:continue
                        old=features(contract(x['sql']))
                        updated=features(contract(y['sql']))
                        own_before=features(contract(raw[j]['pred_sql']))
                        changed=[k for k in supplied if k in ('sources','where','group','having','joins')
                                 and supplied[k]==updated.get(k) and supplied[k]!=old.get(k) and supplied[k]!=own_before.get(k)]
                        donors.append(dict(recipient=j+1,donor=leader+1,gain=y['ts'],matching_new_binding=changed))
            sources_flip=[i+1 for i,(x,y) in enumerate(zip(a,b)) if x['ts']!=y['ts']]
            same_input_change=[i+1 for i,(x,y) in enumerate(zip(a,b)) if x['prompts'] and x['prompts']==y['prompts'] and x['sql']!=y['sql']]
            base_slot=choice[0]['slot']
            displaced=not win and a[base_slot]['ts'] and not b[base_slot]['ts']
            correct_sql=choice[int(win)]['sql']
            sig=execute(ds,db,correct_sql)[1]
            corresponding_votes=[sum(sig is not None and execute(ds,db,x['sql'])[1]==sig for x in pool) for pool in (a,b)]
            correct_votes=[sum(x['ts'] for x in pool) for pool in (a,b)]
            if tid==flip:
                label='win' if win else 'loss'
                types[label][classify]+=1
                types[label]['changed_literal_scope_or_binding_observed']+=any(d['matching_new_binding'] for d in donors)
                types[label]['same_input_sql_change_observed']+=bool(same_input_change)
                types[label]['correct_result_votes_increased']+=corresponding_votes[1]>corresponding_votes[0]
                types[label]['correct_result_votes_decreased']+=corresponding_votes[1]<corresponding_votes[0]
                types[label]['original_submission_slot_lost']+=displaced
            events.append(dict(tid=tid,question=row['q'],choice=choice,independent=a,sql_prev=b,
                               pool_type=classify,slot_flips=sources_flip,intervened_bindings=donors,
                               same_input_sql_changes=same_input_change,correct_votes=correct_votes,
                               correct_result_votes=corresponding_votes,original_submission_slot_lost=displaced))
        detail.append(dict(did=did,db=db,win=win,first_sql_delta=earliest,first_ts_delta=flip,events=events))
    assert (sum(r['win'] for r in detail),sum(not r['win'] for r in detail))==({'sparc':(6,4),'cosql':(5,1)}[ds])
    return dict(counts=types,flips=detail)

def cost(ds):
    path=HERE.parent/'e395_history_and_cost'/f'measurements_{ds}.jsonl'
    rows=[r for r in map(json.loads,path.open()) if r['arm']=='seven']
    result={}
    for slot in sorted({r['slot_or_seed'] for r in rows}):
        req=[q for row in rows if row['slot_or_seed']==slot for q in row['requests']]
        result[str(slot)]=dict(requests=len(req),prompt=sum(x['usage']['prompt_tokens'] for x in req),
                                     completion=sum(x['usage']['completion_tokens'] for x in req))
    return result

if __name__=='__main__':
    cache=pickle.loads((SOURCE/'candidate_cache.pkl').read_bytes())
    for ds in ('sparc','cosql'):
        dst=HERE/f'audit_{ds}.json'
        result=audit(ds,cache)
        dst.write_text(json.dumps(dict(result,requests=cost(ds)),ensure_ascii=False,indent=1))
        print(ds,result['counts'],cost(ds),flush=True)
