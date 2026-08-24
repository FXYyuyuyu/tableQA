#!/usr/bin/env python3
"""User-requested deep dive: Oracle@K curve (greedy-by-marginal-contribution) + vote-count
harvestability analysis. Answers:
  (a) is Oracle@5 already high enough that 5 branches suffice for trajectory generation;
  (b) when the best branch (e030b) is wrong, does the correct answer usually appear with >=2
      votes among the top-5 set (majority-harvestable) or only 1 vote (needle, unharvestable);
  (c) how much oracle inflation comes from known-broken branches' accidental correctness.
"""
import json, os, sys
from collections import Counter, defaultdict
sys.path.insert(0, os.getcwd())
from t2sql.genutil import ex_correct
from t2sql import executor

RUNS = ['e005_full_qwen','e007_mult_qwen','e008a_state_hist','e008b_binding',
 'e008c_transition_qwen','e010_slotvalue_qwen','e012_rolestate_qwen','e013_iso_retrieval_qwen',
 'e014_iso_reason_qwen','e015_embed_retrieval_qwen','e016_ctxembed_qwen','e017_think_qwen',
 'e018_plain_think_qwen','e019_par_repro','e020_think_iso_retrieval','e028_frame_qwen',
 'e029_mschema_qwen','e030_online_repair','e030b_history_repair']
TOP5 = ['e030b_history_repair','e014_iso_reason_qwen','e008a_state_hist',
        'e008b_binding','e020_think_iso_retrieval']   # greedy order from e035

def load(run):
    d={}
    for l in open(f'src/runs/{run}/traces.jsonl',encoding='utf-8'):
        t=json.loads(l); d[(t['dialog_id'],t['turn_id'])]=t
    return d

def deno(sql, db):
    if not sql: return None
    ex=executor.run(sql,db)
    if ex.status!='ok': return None
    o=sorted(range(len(ex.columns)),key=lambda i:ex.columns[i].lower())
    return frozenset(tuple(r[i] for i in o) for r in ex.rows)

def main():
    data={r:load(r) for r in RUNS}
    keys=sorted(set.intersection(*[set(d) for d in data.values()]),key=lambda k:(int(k[0]),k[1]))
    corr={k:{r:bool(ex_correct(data[r][k]['pred_sql'],data[r][k]['gold'],data[r][k]['db_id']))
             for r in RUNS} for k in keys}

    # (a) Oracle@K along the greedy order (recompute greedy here for the curve)
    remaining=set(keys); chosen=[]; curve=[]
    while remaining and len(chosen)<len(RUNS):
        best,bg=None,-1
        for r in RUNS:
            if r in chosen: continue
            g=sum(corr[k][r] for k in remaining)
            if g>bg: bg,best=g,r
        chosen.append(best)
        remaining-={k for k in remaining if corr[k][best]}
        curve.append((len(chosen),best,1-len(remaining)/len(keys)))
    print('=== Oracle@K (greedy-by-marginal) ===')
    for K in [1,2,3,5,8,19]:
        if K<=len(curve): print(f'  Oracle@{K:2d} = {100*curve[K-1][2]:.2f}%   (added: {curve[K-1][1]})')

    # (c) broken-branch inflation
    clean=[r for r in RUNS if r not in ('e008b_binding','e012_rolestate_qwen')]
    oc=sum(any(corr[k][r] for r in clean) for k in keys)/len(keys)
    oa=sum(any(corr[k].values()) for k in keys)/len(keys)
    print(f'\n=== (c) broken-branch inflation ===')
    print(f'  all19 {100*oa:.2f}%  vs excl-broken {100*oc:.2f}%  -> inflation {100*(oa-oc):.2f}pp (small)')

    # (b) vote-count harvestability on TOP5, restricted to turns where e030b (best solo) is WRONG
    n_wrong=0; correct_present=0; ge2=0; eq1=0
    for k in keys:
        if corr[k]['e030b_history_repair']: continue
        n_wrong+=1
        db=data[TOP5[0]][k]['db_id']; gold=data[TOP5[0]][k]['gold']
        dens=[]
        gold_d=deno(gold,db)
        for r in TOP5:
            s=data[r][k]['pred_sql']; d=deno(s,db)
            dens.append((r,d,corr[k][r]))
        if not any(c for _,_,c in dens): continue
        correct_present+=1
        # votes for the correct denotation among the 5
        cnt=Counter(d for _,d,_ in dens if d is not None)
        # find denotation of a correct candidate
        d_corr=[d for _,d,c in dens if c and d is not None]
        if d_corr and cnt[d_corr[0]]>=2: ge2+=1
        else: eq1+=1
    print(f'\n=== (b) harvestability on e030b-WRONG turns (n={n_wrong}), TOP5 set ===')
    print(f'  some TOP5 branch has the correct answer: {correct_present} ({100*correct_present/max(n_wrong,1):.0f}%)')
    print(f'    correct answer has >=2/5 votes: {ge2}  (majority-harvestable)')
    print(f'    correct answer has only 1 vote: {eq1}  (needle -> vote CANNOT find it)')

if __name__=='__main__':
    main()
