"""Replay the unchanged selector and display check on each fixed four-chain pool."""
from collections import Counter,defaultdict
from itertools import combinations
import json
import os
import pickle
from pathlib import Path
import shutil
import sys

import sqlparse
from checks import choose

CODE=Path(__file__).resolve().parent
HERE=Path(os.getenv('E539_RESULTS',CODE))
BASE=CODE.parent
ds,stage=sys.argv[1:3]
sys.argv=sys.argv[:2]
sys.path.insert(0,str(BASE/'e526_specialized_trio'))
import score526 as score
from state import MODES, route

def read(path):
    return json.loads(path.read_text())
def write(path,val):
    path.write_text(json.dumps(val,ensure_ascii=False,indent=1))

def paired(items,a,b):
    return [sum(x[a] and not x[b] for x in items),sum(x[b] and not x[a] for x in items)]

def run():
    base_arms=('independent',) if stage=='independent' else ('independent','fact','structured')
    arms=(*base_arms,*(a+'_checked' for a in base_arms))
    ids=read(HERE/f'plan_{ds}.json')
    meta=read(BASE/f'e383_baseline_interface/pool_{ds}_scoped_values.json')
    traces={did:{a:read(HERE/'rollouts'/ds/a/f'{did}.json') for a in base_arms} for did in ids}
    inputs=[]
    jobs=set()
    for i,r in enumerate(meta):
        did,tid=r['did'],r['tid']
        if did not in traces:continue
        pools={a:[it['sql'] if len(sqlparse.split(it['sql']))==1 else '' for it in trace[tid]] for a,trace in traces[did].items()}
        pools.update({f'{k}_checked':v for k,v in list(pools.items())})
        inputs.append((i,r,pools))
        jobs.update((ds,s,r['gold'],r['db']) for pool in pools.values() for s in pool)
    assert len(inputs)==sum(len(t['independent']) for t in traces.values())
    score.HERE=HERE
    out=HERE/'score_cache'
    out.mkdir(exist_ok=True)
    for k in ('prepare','labels'):
        src=BASE/'e536_reciprocal_messages/panel/score_cache'/f'{k}_{ds}.pkl'
        if src.exists() and not (out/src.name).exists():
            shutil.copyfile(src,out/src.name)
    cache=pickle.loads((score.ARCHIVE/'candidate_cache.pkl').read_bytes())
    empty=next(v for (_,s,_,_),v in cache.items() if not s and not v['error'])
    for job in jobs:
        if not job[1]:
            cache[job]=empty
    score.prepare(ds,jobs,cache)
    system=score.frozen_system()
    rows=score.select_rows(ds,inputs,jobs,arms,cache,{ds:{'S':system}},
              resolve=lambda arm,row,fallback:choose(row,fallback) if arm.endswith('_checked') else fallback)
    label_key=lambda r,s:('train',ds,r['db'],s,r['gold'])
    pending={label_key(r,s) for r in rows for arm in r['arms'].values() for s in [arm['chosen'],*arm['slots']] if s}
    grades=score.label(ds,pending)
    by_did=defaultdict(list)
    totals=defaultdict(Counter)
    utterance={}
    receiver=defaultdict(Counter)
    for r in rows:
        did,tid=r['did'],r['tid']
        for a,v in r['arms'].items():
            v['label']=grades[label_key(r,v['chosen'])] if v['chosen'] else score.ZERO
            v['ok']=[bool(s) and grades[label_key(r,s)]['ts'] for s in v['slots']]
            totals[a]['coverage']+=any(v['ok'])
            execution=[system._E.get((r['db'],s)) for s in v['slots']]
            for j,k in combinations(range(4),2):
                totals[a]['same_wrong_pairs']+=bool(execution[j] and execution[k] and execution[j]['sig']==execution[k]['sig'] and not v['ok'][j] and not v['ok'][k])
            if a.endswith('_checked'):continue
            tr=traces[did][a][tid]
            for slot,item in enumerate(tr):
                for field in ('prompt_tokens','completion_tokens'):
                    totals[a][field]+=item['usage'][field]
                totals[a]['requests']+=1
                totals[a][list(MODES)[slot]+'_correct']+=v['ok'][slot]
                totals[a][list(MODES)[slot]+'_unique']+=v['ok'][slot] and sum(v['ok'])==1
            if a!='independent':
                ctrl=r['arms']['independent']
                first=next((t for t,turn in enumerate(traces[did][a]) if any(n['packets'] for n in turn)),None)
                if first is None or tid<first:
                    assert [n['request'] for n in tr]==[n['request'] for n in traces[did]['independent'][tid]]
                assert tr[0]['request']==traces[did]['independent'][tid][0]['request']
                if any(n['packets'] for n in tr):
                    receiver[a]['message_turns']+=1
                    for slot,item in enumerate(tr):
                        if not item['packets']:continue
                        receiver[a]['recipient_slots']+=1
                        receiver[a]['receiver_win']+=v['ok'][slot] and not ctrl['ok'][slot]
                        receiver[a]['receiver_loss']+=ctrl['ok'][slot] and not v['ok'][slot]
        independent=traces[did]['independent'][tid]
        previous=utterance.get(did)
        proposals,conflicts=route([n['state'] for n in traces[did]['independent'][tid-1]],r['q'],previous,tid,
                          report_conflicts=True) if tid else ([[]]*4,[])
        r['possible']=proposals
        r['conflicts']=conflicts
        utterance[did]=r['q']
        by_did[did].append(r)
    diagnostic=Counter()
    first_details=[]
    for did,rs in by_did.items():
        bad=next((r['tid'] for r in rs if not r['arms']['independent']['label']['ts']),None)
        first=next((r['tid'] for r in rs if any(r['possible'])),None)
        if bad is None:
            diagnostic['all_correct_with_possible_message']+=first is not None
            diagnostic['all_correct_with_rejected_conflict']+=any(r['conflicts'] for r in rs)
        else:
            diagnostic['failed_dialogues']+=1
            diagnostic['first_wrong_is_turn0']+=bad==0
            diagnostic['no_edge_in_dialogue']+=first is None
            diagnostic['first_edge_after_first_error']+=first is not None and first>bad
            diagnostic['first_edge_no_later_than_first_error']+=first is not None and first<=bad
            if first is not None and first<=bad:
                first_details.append(dict(did=did,db=rs[0]['db'],first_edge=first,first_error=bad,question=rs[bad]['q'],
                                          available_answer=any(rs[bad]['arms']['independent']['ok'])))
        diagnostic['possible_message_turns']+=sum(any(r['possible']) for r in rs)
        diagnostic['blocked_conflict_turns']+=sum(bool(r['conflicts']) for r in rs)
    flags=[{a:r['arms'][a]['label']['ts'] for a in arms} for r in rows]
    whole=[{a:all(r['arms'][a]['label']['ts'] for r in rs) for a in arms} for rs in by_did.values()]
    for a in arms:
        totals[a]['QM']=sum(x[a] for x in flags)
        totals[a]['IM']=sum(x[a] for x in whole)
    pairs=[(f'{a}_checked',a) for a in base_arms]
    if stage!='independent':
        pairs.extend([('fact','independent'),('structured','independent'),('structured','fact'),
                       ('structured_checked','independent_checked'),('structured_checked','fact_checked')])
    report=dict(dialogues=len(by_did),turns=len(rows),scores=totals,diagnostic=diagnostic,first_details=first_details,
                receivers=receiver,comparisons={f'{a}-{b}':dict(QM=paired(flags,a,b),IM=paired(whole,a,b),
                    coverage=paired([{k:any(r['arms'][k]['ok']) for k in (a,b)} for r in rows],a,b),
                    flips=[dict(did=r['did'],tid=r['tid'],win=r['arms'][a]['label']['ts'])
                           for r in rows if r['arms'][a]['label']['ts']!=r['arms'][b]['label']['ts']]) for a,b in pairs})
    write(HERE/f'{stage}_{ds}.json',report)
    write(HERE/f'rows_{stage}_{ds}.json',rows)
    print(ds,json.dumps(report,ensure_ascii=False),flush=True)

if __name__=='__main__':
    run()
