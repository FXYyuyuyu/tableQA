"""Score the fixed three-call pools and trace where any peer correction is lost."""
from collections import Counter,defaultdict
from itertools import combinations
import json
import os
from multiprocessing import get_context
from pathlib import Path
import pickle
import sys

import numpy as np
import sqlparse
from units import HERE as CODE, EXPS, bound, execute, key, simple_filters
from run542 import ARMS as CORE_ARMS,read

HERE=CODE/'verified' if os.getenv('E542_VERIFIED')=='1' else CODE
ARMS=('private','verified') if HERE!=CODE else CORE_ARMS

DS=sys.argv[1]
sys.argv=sys.argv[:2]
sys.path.insert(0,str(EXPS/'e526_specialized_trio'))
import score526 as score
sys.path.insert(0,str(EXPS/'e541_disagreement_witness'))
from checks import contrasts,text_proof

def checked_submission(ds,row,notes):
    db,slots=row['db'],row['slots']
    def normalized(sql):
        return key(bound(ds,db,sql)) or sql
    excluded={normalized(slots[n['fail_slot']]) for n in notes}
    if normalized(row['chosen']) not in excluded:
        return row['chosen']
    viable={normalized(s):s for s in slots if s and execute(ds,db,s)[0]!='error'}
    remaining=viable.keys()-excluded
    supported={normalized(slots[n['pass_slot']]) for n in notes}
    if len(remaining)==1 and remaining<=supported:
        return viable[next(iter(remaining))]
    return row['chosen']

def write(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=1))

def warm(ds,jobs,cache):
    __import__('sel')
    score.prepare(ds,jobs,cache)

def paired(grouped,a,b):
    times=[]
    differences=[]
    qm=Counter()
    im=Counter()
    changes=[]
    for did,rows in grouped.items():
        x=[r['arms'][a]['label']['ts'] for r in rows]
        y=[r['arms'][b]['label']['ts'] for r in rows]
        times.append(len(x))
        differences.append((sum(x)-sum(y),int(all(x))-int(all(y))))
        im['win']+=all(x) and not all(y)
        im['loss']+=all(y) and not all(x)
        for r,p,q in zip(rows,x,y):
            qm['win']+=p and not q
            qm['loss']+=q and not p
            xa,ya=(any(r['arms'][arm]['ok']) for arm in (a,b))
            qm['coverage_gain']+=xa and not ya
            qm['coverage_loss']+=ya and not xa
            if p!=q:
                changes.append(dict(did=did,tid=r['tid'],win=p))
    draws=np.random.default_rng(542).integers(len(times),size=(10000,len(times)))
    diff=np.asarray(differences)[draws].sum(axis=1)
    denom=np.column_stack((np.asarray(times)[draws].sum(axis=1),np.full(10000,len(times))))
    interval=np.percentile(100*diff/denom,[2.5,97.5],axis=0).T.tolist()
    return dict(QM=qm,IM=im,ci=interval,changes=changes)

def valid(sql):
    return sql if len(sqlparse.split(sql))==1 else ''

def physical_use(ds,db,sql,item):
    evidence=item['evidence']
    if evidence['type']!='verified_database_value':
        return False
    tree=bound(ds,db,sql)
    value=item['value']
    return bool(tree and any(key(p.left)==value['field'] and p.right.this==value['literal'] and
                              p.key==value['comparison'] for _,p in simple_filters(tree)))

def run(ds):
    ids=read(HERE/f'plan_{ds}.json')
    traces={did:read(HERE/'rollouts'/ds/f'{did}.json') for did in ids}
    meta=read(EXPS/f'e383_baseline_interface/pool_{ds}_scoped_values.json')
    legacy=read(EXPS/f'e523_compact_roster/rows_full_{ds}.json')
    inputs=[]
    jobs=set()
    for index,r in enumerate(meta):
        did,tid=r['did'],r['tid']
        if did not in traces:continue
        tr=traces[did][tid]
        pools={arm:[valid(tr['I']['sql']),valid(tr['E']['sql']),valid(tr['L'][arm]['sql'])] for arm in ARMS}
        inputs.append((index,r,pools))
        jobs.update((ds,s,r['gold'],r['db']) for pool in pools.values() for s in pool)
    assert len(inputs)==sum(map(len,traces.values()))
    out=HERE/'score_cache'
    out.mkdir(exist_ok=True)
    score.HERE=HERE
    cache=pickle.loads((score.ARCHIVE/'candidate_cache.pkl').read_bytes())
    fname=out/f'prepare_{ds}.pkl'
    if fname.exists():cache.update(pickle.loads(fname.read_bytes()))
    if HERE!=CODE:
        earlier=CODE/'score_cache'/fname.name
        if earlier.exists():cache.update(pickle.loads(earlier.read_bytes()))
    empty=next(v for (_,s,_,_),v in cache.items() if not s and not v['error'])
    cache.update({job:empty for job in jobs if not job[1]})
    if jobs-cache.keys():
        child=get_context('fork').Process(target=warm,args=(ds,jobs,cache))
        child.start()
        child.join()
        assert child.exitcode==0
        cache.update(pickle.loads(fname.read_bytes()))
    rows=score.select_rows(ds,inputs,jobs,ARMS,cache,{ds:{'S':score.frozen_system()}})
    histories=defaultdict(list)
    for r in rows:
        did=r['did']
        base=dict(did=did,tid=r['tid'],db=r['db'],q=r['q'])
        for arm in ARMS:
            before=r['arms'][arm]
            narrowed=dict(base,chosen=before['chosen'],slots=before['slots'])
            notes=[]
            for k,c in enumerate(contrasts(ds,r['db'],narrowed['slots'])):
                n=text_proof(c,r['q'],histories[did],r['tid'])
                if n:notes.append(dict(n,source='text',question_id=k))
            selected=checked_submission(ds,narrowed,notes)
            r['arms'][arm+'_checked']=dict(before,chosen=selected)
        histories[did].append(base)
    request=lambda r,s:('train',ds,r['db'],s,r['gold'])
    all_jobs={request(r,s) for r in rows for v in r['arms'].values() for s in [v['chosen'],*v['slots']] if s}
    grades={}
    if HERE!=CODE:
        earlier=CODE/'score_cache'/f'labels_{ds}.pkl'
        if earlier.exists():grades.update(pickle.loads(earlier.read_bytes()))
    grades.update(score.label(ds,all_jobs-grades.keys()))
    grouped=defaultdict(list)
    trackers=defaultdict(Counter)
    totals=defaultdict(Counter)
    role_counts=Counter()
    for (index,_,_),r in zip(inputs,rows):
        did,tid=r['did'],r['tid']
        tr=traces[did][tid]
        for arm,v in r['arms'].items():
            v['label']=grades[request(r,v['chosen'])] if v['chosen'] else score.ZERO
            v['ok']=[bool(s) and grades[request(r,s)]['ts'] for s in v['slots']]
            totals[arm]['coverage']+=any(v['ok'])
            if arm not in ARMS:
                continue
            sqls=v['slots']
            sigs=[execute(ds,r['db'],s)[1] for s in sqls]
            totals[arm]['same_wrong_pairs']+=sum(not v['ok'][i] and not v['ok'][j] and sigs[i] is not None and sigs[i]==sigs[j]
                for i,j in combinations(range(3),2))
            for node in (tr['I'],tr['E'],tr['L'][arm]):
                totals[arm]['calls']+=1
                for k in ('prompt_tokens','completion_tokens'):
                    totals[arm][k]+=node['usage'][k]
                totals[arm]['truncated_outputs']+=node['finish']=='length'
        reference=legacy[index]
        assert (reference['did'],reference['tid'])==(did,tid)
        r['arms']['native']=reference['arms']['P167']
        totals['native']['coverage']+=any(r['arms']['native']['ok'])
        b=r['arms']['private']
        for j,role in enumerate(('I','E','L')):
            role_counts[role+'_correct']+=b['ok'][j]
            role_counts[role+'_unique_correct']+=b['ok'][j] and sum(b['ok'])==1
        role_counts['probes']+=len(tr['probes'])
        role_counts['intent_units']+=len(tr['I']['units'])
        role_counts['instance_units']+=len(tr['E']['units'])
        role_counts['logic_units']+=len(tr['L']['private']['units'])
        assert all(r['arms'][arm]['slots'][:2]==b['slots'][:2] for arm in ARMS)
        for arm in ARMS[1:]:
            v=r['arms'][arm]
            actual=tr['L'][arm]
            sent=actual['received']
            counter=trackers[arm]
            counter['trigger_turns']+=bool(sent)
            counter['units']+=len(sent)
            counter['acknowledged_ids']+=len({a['id'] for a in actual['consumed']})
            counter['accepted_ids']+=len({a['id'] for a in actual['consumed'] if a['action'] in ('supplement','correct','reinforce')})
            counter['changed_SQL_when_sent']+=bool(sent) and v['slots'][-1]!=b['slots'][-1]
            counter['changed_state_when_sent']+=bool(sent) and actual['state']!=tr['L']['private']['state']
            counter['receiver_gain']+=v['ok'][-1] and not b['ok'][-1]
            counter['receiver_loss']+=b['ok'][-1] and not v['ok'][-1]
            counter['receiver_gain_when_base_correct']+=v['ok'][-1] and not b['ok'][-1] and b['label']['ts']
            counter['corrected_receiver_and_submitted']+=v['ok'][-1] and not b['ok'][-1] and v['label']['ts'] and not b['label']['ts']
            counter['previously_all_wrong_with_improvement']+=not any(b['ok']) and any(v['ok'])
            counter['previously_all_wrong_with_submission_improvement']+=not any(b['ok']) and v['label']['ts'] and not b['label']['ts']
            counter['newly_realized_exact_instance_binding']+=sum(
                physical_use(ds,r['db'],v['slots'][-1],z) and not physical_use(ds,r['db'],b['slots'][-1],z) for z in sent)
        grouped[did].append(r)
    for arm in totals:
        totals[arm]['QM']=sum(r['arms'][arm]['label']['ts'] for r in rows)
        totals[arm]['IM']=sum(all(r['arms'][arm]['label']['ts'] for r in g) for g in grouped.values())
    for did,group in grouped.items():
        first_wrong=next((r['tid'] for r in group if not r['arms']['private']['label']['ts']),None)
        for arm in ARMS[1:]:
            first=next((r['tid'] for r in group if traces[did][r['tid']]['L'][arm]['received']),None)
            trackers[arm]['dialogues_with_messages']+=first is not None
            trackers[arm]['first_message_before_or_at_control_error']+=first is not None and first_wrong is not None and first<=first_wrong
            for r in group:
                tid=r['tid']
                l=traces[did][tid]['L']
                if first is None or tid<first:
                    assert l[arm]['request']==l['private']['request']
                elif tid>first and not l[arm]['received']:
                    a,b=(r['arms'][name]['label']['ts'] for name in (arm,'private'))
                    trackers[arm]['later_no_message_submission_win']+=a and not b
                    trackers[arm]['later_no_message_submission_loss']+=b and not a
    comparisons=[('private','native'),*[(a,'private') for a in ARMS[1:]],
                 *[(a+'_checked','private_checked') for a in ARMS[1:]],
                 *[(a+'_checked',a) for a in ARMS]]
    if 'hybrid' in ARMS:
        comparisons.append(('hybrid','current'))
    result=dict(turns=len(rows),dialogues=len(grouped),totals=totals,trackers=trackers,
                roles=role_counts,comparisons={f'{a}-{b}':paired(grouped,a,b) for a,b in comparisons})
    write(HERE/f'results_{ds}.json',result)
    write(HERE/f'rows_{ds}.json',rows)
    print(ds,json.dumps(result,ensure_ascii=False),flush=True)

if __name__=='__main__':
    run(DS)
