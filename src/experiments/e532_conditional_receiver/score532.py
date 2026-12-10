"""Unified paired TS score with a predeclared execution-tie adjudication."""
from collections import Counter, defaultdict
import os
from pathlib import Path
import pickle
import sys

import numpy as np
import sqlparse

CODE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get('E532_RESULTS',CODE))
ablation=os.getenv('E532_ABLATION','')
HERE=ROOT/ablation if ablation else ROOT/'direct' if os.getenv('DIRECT_RECEIVER')=='1' else ROOT/'probe' if os.getenv('PROBE_WITNESS')=='1' else ROOT
BASE=CODE.parent
ds=sys.argv[1]
sys.path.insert(0,str(BASE/'e526_specialized_trio'))
import score526 as score
sys.path.insert(0,str(BASE/'e476_evolutionary_chains'))
from policy import execute
score.HERE=HERE
read=score.read
ARMS=('three','ordinary','messages','tie_choice','gated_ordinary','gated_messages','gated_choice',
      'split_ordinary','split_messages','split_consistent_ordinary','split_consistent_messages')

def prepare_inputs():
    meta=read(BASE/f'e383_baseline_interface/pool_{ds}_scoped_values.json')
    donors=Path(os.environ.get('E532_DONORS',BASE/'e531_reconstructed'))
    panel=read(donors/f'plan_{ds}.json')
    traces={did:read(HERE/'rollouts'/ds/f'{did}.json') for did in panel}
    prior=donors/f'rows_{ds}_partial{len(panel)}.json'
    reference={(r['did'],r['tid']):r for r in read(prior)}
    rows=[]
    jobs=set()
    for i,t in enumerate(meta):
        did,tid=t['did'],t['tid']
        if did not in traces:
            continue
        entry=traces[did][tid]
        seq={a:[*entry['donors'],entry[b]['sql']] for a,b in [('ordinary','control'),('messages','shared')]}
        seq['three']=entry['donors']
        seq['tie_choice']=seq['messages']
        seq['gated_ordinary']=seq['ordinary'] if entry['message'] else seq['three']
        seq['gated_messages']=seq['messages'] if entry['message'] else seq['three']
        seq['gated_choice']=seq['gated_messages']
        split=entry['message'] and entry['message'][2]==entry['message'][3] and entry['message'][2]>=2
        seq['split_ordinary']=seq['ordinary'] if split else seq['three']
        seq['split_messages']=seq['messages'] if split else seq['three']
        seq['split_consistent_ordinary']=seq['split_ordinary']
        seq['split_consistent_messages']=seq['split_messages']
        seq={a:[s if len(sqlparse.split(s))==1 else '' for s in pool] for a,pool in seq.items()}
        rows.append((i,t,seq))
        jobs.update((ds,s,t['gold'],t['db']) for pool in seq.values() for s in pool)
    assert len(traces)==len(panel) and len(rows)==sum(map(len,traces.values()))
    return rows,jobs,traces,reference

def signature(db,sql):
    status,sig,_=execute(ds,db,sql)
    return sig if status in ('ok','empty') else None

def run():
    inputs,jobs,traces,reference=prepare_inputs()
    cache=pickle.loads((score.ARCHIVE/'candidate_cache.pkl').read_bytes())
    empty=next(v for (_,s,_,_),v in cache.items() if not s and not v['error'])
    for job in jobs:
        if not job[1]:cache[job]=empty
    baseline=Path(os.environ.get('E532_DONORS',BASE/'e531_reconstructed'))/'score_cache'
    out_cache=HERE/'score_cache'
    out_cache.mkdir(exist_ok=True)
    for tag in ('prepare','labels'):
        fname=f'{tag}_{ds}.pkl'
        dest=out_cache/fname
        if not dest.exists():
            dest.write_bytes((baseline/fname).read_bytes())
    system=score.frozen_system()
    score.prepare(ds,jobs,cache)
    checks=defaultdict(dict)
    def resolve(arm,row,fallback):
        consistent=arm.startswith('split_consistent_')
        if arm not in ('tie_choice','gated_choice') and not consistent:
            return fallback
        did,tid,db=row['did'],row['tid'],row['db']
        trace=traces[did][tid]
        if not trace['message']:
            return fallback
        options=trace['message'][1]
        nominal=trace['shared']['choice']
        cands=row['cands']
        sigs=[signature(db,c['sql']) for c in cands]
        if consistent:
            if len(sigs)==4 and sigs[-1] is not None and sigs[-1] in sigs[:-1]:
                return cands[-1]
            return fallback
        counts=Counter(s for s in sigs if s is not None)
        if not counts:
            return fallback
        lead=max(counts.values())
        if sum(v==lead for v in counts.values())<2:
            return fallback
        idx=options.get(nominal)
        if idx is None or sigs[idx] is None or sigs[idx]!=sigs[-1] or counts[sigs[idx]]!=lead:
            return fallback
        chosen=cands[idx]
        checks[(arm,did,tid)]=dict(chosen=idx,is_different=chosen['sql']!=fallback['sql'])
        return chosen
    scored=score.select_rows(ds,inputs,jobs,ARMS,cache,{ds:{'S':system}},resolve=resolve)
    key=lambda r,s:('train',ds,r['db'],s,r['gold'])
    pending={key(r,s) for r in scored for a in r['arms'].values() for s in a['slots']+[a['chosen']] if s}
    grades=score.label(ds,pending)
    grouped=defaultdict(list)
    gate=Counter()
    receiver=Counter()
    for r in scored:
        k=r['did'],r['tid']
        event=traces[k[0]][k[1]]
        r['message']=bool(event['message'])
        r['check']=checks.get(('tie_choice',*k))
        r['nomination']=event['shared']['choice']
        for a,v in r['arms'].items():
            v['label']=grades[key(r,v['chosen'])] if v['chosen'] else score.ZERO
            v['ok']=[bool(s) and grades[key(r,s)]['ts'] for s in v['slots']]
        x=r['arms']['three']
        assert x['chosen']==reference[k]['arms']['roles']['chosen'] and x['ok']==reference[k]['arms']['roles']['ok']
        if r['message']:
            a=r['arms']['ordinary']
            gate['triggered']+=1
            gate['has_answer']+=any(x['ok'])
            gate['ordinary_right']+=a['label']['ts']
            gate['ordinary_wrong_donor_right']+=not a['label']['ts'] and any(x['ok'])
            gate['split_triggered']+=event['message'][2]==event['message'][3] and event['message'][2]>=2
            gate['synthetic_witness']+='synthetic_tests' in event['message'][0]
            gate['prior_retention']+='retention' in event['message'][0]
            gate[f"{event['message'][2]}_different_results"]+=1
            receiver['win']+=r['arms']['messages']['ok'][-1] and not a['ok'][-1]
            receiver['loss']+=a['ok'][-1] and not r['arms']['messages']['ok'][-1]
            if not any(x['ok']):
                receiver['new_coverage']+=r['arms']['messages']['ok'][-1] and not a['ok'][-1]
        grouped[k[0]].append(r)
    lengths=np.array([len(g) for g in grouped.values()])
    draw=np.random.default_rng(532).integers(len(lengths),size=(10000,len(lengths)))
    scores={};comparisons={}
    for a in ARMS:
        scores[a]={'correct_turns':sum(r['arms'][a]['label']['ts'] for r in scored),
                   'correct_dialogues':sum(all(r['arms'][a]['label']['ts'] for r in v) for v in grouped.values()),
                   'candidate_coverage':sum(any(r['arms'][a]['ok']) for r in scored)}
    pairs=[('ordinary','three'),('messages','ordinary'),('tie_choice','ordinary'),('tie_choice','messages'),
           ('gated_ordinary','three'),('gated_messages','gated_ordinary'),('gated_choice','gated_ordinary'),
           ('gated_messages','three'),('split_messages','split_ordinary'),('split_messages','three'),
           ('split_consistent_messages','split_consistent_ordinary'),('split_consistent_messages','three')]
    for a,b in pairs:
        counts=Counter()
        diffs=[]
        flips=[]
        for did,rs in grouped.items():
            signs=[];correct=[]
            for r in rs:
                av,bv=(r['arms'][name] for name in (a,b))
                flag=(av['label']['ts'],bv['label']['ts'])
                correct.append(flag)
                diff=int(flag[0])-int(flag[1])
                signs.append(diff)
                counts['cover_gain']+=any(av['ok']) and not any(bv['ok'])
                counts['cover_loss']+=any(bv['ok']) and not any(av['ok'])
                if diff:
                    flips.append(dict(did=did,tid=r['tid'],win=diff>0,sent=r['message']))
                    counts['qm_win' if diff>0 else 'qm_loss']+=1
            delta=int(all(x[0] for x in correct))-int(all(x[1] for x in correct))
            if delta:counts['im_win' if delta>0 else 'im_loss']+=1
            diffs.append((sum(signs),delta))
        sums=np.array(diffs)[draw].sum(axis=1)
        ci=np.percentile(100*sums/np.column_stack((lengths[draw].sum(axis=1),np.full(len(draw),len(lengths)))),[2.5,97.5],axis=0).T.tolist()
        comparisons[f'{a}-{b}']=dict(counts=counts,ci=ci,flips=flips)
    output=dict(turns=len(scored),dialogues=len(grouped),scores=scores,comparisons=comparisons,gate=gate,receiver=receiver,
                tie_proposals=sum(k[0]=='tie_choice' for k in checks),tie_changed=sum(c['is_different'] for k,c in checks.items() if k[0]=='tie_choice'),
                gated_calls_per_turn=3+gate['triggered']/len(scored))
    score.write(HERE/f'results_{ds}.json',output)
    score.write(HERE/f'rows_{ds}.json',scored)
    print(ds,output,flush=True)

if __name__=='__main__':
    run()
