"""Score fixed three-chain cores, paired branches, budgets and IM opportunities."""
from collections import Counter,defaultdict
from fcntl import flock, LOCK_EX
from multiprocessing import get_context
import json
from pathlib import Path
import pickle
import shutil
import sys

import numpy as np
import sqlparse
from tokenizers import Tokenizer

from plan540 import HERE, BASE, CORE, RECEIVER, archive, chains, read
from accept import verdict
DS,PANEL=sys.argv[1:3]
sys.argv=sys.argv[:2]
sys.path.insert(0,str(BASE/'e526_specialized_trio'))
import score526 as scorer

ARMS=('A','B','C','D')

def warm_prepare(ds,jobs,cache):
    # Initialize the legacy selection imports before any per-candidate
    # alarm, so startup is shared by the worker pool and not timed as SQL.
    __import__('sel')
    scorer.prepare(ds,jobs,cache)

def write(path,packet):
    path.write_text(json.dumps(packet,ensure_ascii=False,indent=1))

def valid(sql):
    return sql if len(sqlparse.split(sql))==1 else ''

def compare(grouped,a,b):
    diffs=[]
    lengths=[]
    turns=Counter()
    dialogs=Counter()
    flips=[]
    for did,rows in grouped.items():
        aa=[r['arms'][a]['label']['ts'] for r in rows]
        bb=[r['arms'][b]['label']['ts'] for r in rows]
        ia,ib=all(aa),all(bb)
        dialogs['win']+=ia and not ib
        dialogs['loss']+=ib and not ia
        if ia!=ib:flips.append(dict(did=did,win=ia))
        lengths.append(len(rows))
        diffs.append((sum(aa)-sum(bb),int(ia)-int(ib)))
        turns['win']+=sum(x and not y for x,y in zip(aa,bb))
        turns['loss']+=sum(y and not x for x,y in zip(aa,bb))
        turns['cover_gain']+=sum(any(r['arms'][a]['ok']) and not any(r['arms'][b]['ok']) for r in rows)
        turns['cover_loss']+=sum(any(r['arms'][b]['ok']) and not any(r['arms'][a]['ok']) for r in rows)
    lengths=np.array(lengths)
    draws=np.random.default_rng(540).integers(len(lengths),size=(10000,len(lengths)))
    delta=np.array(diffs)[draws].sum(axis=1)*100
    denominator=np.column_stack((lengths[draws].sum(axis=1),np.full(len(draws),len(lengths))))
    ci=np.percentile(delta/denominator,[2.5,97.5],axis=0).T.tolist()
    return dict(QM=turns,IM=dialogs,interval_pp={'QM':ci[0],'IM':ci[1]},im_flips=flips)

def run(ds,panel):
    plan=read(HERE/f'frozen_{ds}.json')[panel]
    raw=archive(ds)
    archive_chosen={(r['did'],r['tid']):r for r in read(BASE/f'e523_compact_roster/rows_full_{ds}.json')}
    orig=read(BASE/f'e383_baseline_interface/pool_{ds}_scoped_values.json')
    tok=Tokenizer.from_file('/data/fxy/models/qwen3-8b/tokenizer.json')
    cores=Counter()
    cost=defaultdict(Counter)
    roll={}
    routed={d for d,v in plan.items() if v['edge']}
    for d in routed:
        roll[d]=read(HERE/'rollouts'/panel/ds/f'{d}.json')
    jobs=set()
    inputs=[]
    for i,r in enumerate(orig):
        d,t=r['did'],r['tid']
        if d not in plan:continue
        tr=chains(raw[d],t)
        for k in CORE:
            node=tr[k]
            req=node['requests']
            cores['calls']+=len(req)
            cores['prompt_logged']+=sum(int(q['prompt_tokens']) for q in req)
            cores['completion_retokenized']+=len(tok.encode(node['response'],add_special_tokens=False).ids)
        seq={a:[valid(tr[k]['pred_sql']) for k in CORE] for a in ARMS}
        fork=roll.get(d)
        if fork and t>=fork['first']:
            step=fork['turns'][t-fork['first']]
            for arm in ('B','C','D'):
                seq[arm].append(valid(step[arm]['sql']))
                cost[arm]['extra_calls']+=1
                cost[arm]['extra_prompt_tokens']+=step[arm]['usage']['prompt_tokens']
                cost[arm]['extra_completion_tokens']+=step[arm]['usage']['completion_tokens']
                cost[arm]['history_text_fallback']+=step[arm]['history_text_fallback']
        jobs.update((ds,s,r['gold'],r['db']) for p in seq.values() for s in p)
        inputs.append((i,r,seq))
    assert len(inputs)==sum(r['turns'] for r in plan.values())
    directory=HERE/f'{panel}_scores'
    directory.mkdir(exist_ok=True)
    scorer.HERE=directory
    local=directory/'score_cache'
    local.mkdir(exist_ok=True)
    for kind in ('labels','prepare'):
        f=f'{kind}_{ds}.pkl'
        old=HERE/'pilot_scores'/'score_cache'/f
        if not (local/f).exists() and old.exists() and old!=local/f:
            shutil.copyfile(old,local/f)
    cache=pickle.loads((scorer.ARCHIVE/'candidate_cache.pkl').read_bytes())
    empty=next(v for (_,s,_,_),v in cache.items() if not s and not v['error'])
    for request in jobs:
        if not request[1]:cache[request]=empty
    prep=local/f'prepare_{ds}.pkl'
    if prep.exists():
        cache.update(pickle.loads(prep.read_bytes()))
    if jobs-cache.keys():
        prep_process=get_context('fork').Process(target=warm_prepare,args=(ds,jobs,cache))
        prep_process.start()
        prep_process.join()
        if prep_process.exitcode:
            raise RuntimeError(f'candidate preparation failed for {ds}/{panel}')
        cache.update(pickle.loads(prep.read_bytes()))
    rows=scorer.select_rows(ds,inputs,jobs,ARMS,cache,{ds:{'S':scorer.frozen_system()}})
    key=lambda r,s:('train',ds,r['db'],s,r['gold'])
    requested={key(r,s) for r in rows for a in r['arms'].values() for s in a['slots']+[a['chosen']] if s}
    labels={}
    for item in rows:
        base=archive_chosen[item['did'],item['tid']]['arms']['P167']
        output=item['arms']['A']
        assert base['chosen']==output['chosen'] and base['slots']==output['slots']
        labels.update({key(item,s):dict(ts=v) for s,v in zip(base['slots'],base['ok']) if s})
        if base['chosen']:
            labels[key(item,base['chosen'])]=base['label']
    labels.update(scorer.label(ds,requested-labels.keys()))
    grouped=defaultdict(list)
    pipeline=defaultdict(Counter)
    first={}
    for r in rows:
        did,tid=r['did'],r['tid']
        for a,v in r['arms'].items():
            v['label']=labels[key(r,v['chosen'])] if v['chosen'] else scorer.ZERO
            v['ok']=[bool(s) and labels[key(r,s)]['ts'] for s in v['slots']]
        a=r['arms']['A']
        for arm in ('B','C','D'):
            v=r['arms'][arm]
            tag=verdict(ds,r,a['chosen'],v['slots'][-1]) if len(v['slots'])==4 else None
            selected=v['slots'][-1] if tag else a['chosen']
            r['arms'][arm+'_check']=dict(v,chosen=selected,label=labels[key(r,selected)] if selected else scorer.ZERO,check=tag)
        group=grouped[did]
        group.append(r)
        edge=plan[did]['edge']
        if edge and tid==edge['tid']:
            first[did]=r
            for arm,ref in (('C','B'),('D','B'),('C','D')):
                x,y=r['arms'][arm],r['arms'][ref]
                z=pipeline[f'{arm}-{ref}']
                for label,new,old in [('receiver',x['ok'][-1],y['ok'][-1]),('submission',x['label']['ts'],y['label']['ts'])]:
                    z[label+'_win']+=new and not old
                    z[label+'_loss']+=old and not new
                z['receiver_win_A_already_correct']+=x['ok'][-1] and not y['ok'][-1] and a['label']['ts']
                z['receiver_loss_A_correct']+=y['ok'][-1] and not x['ok'][-1] and a['label']['ts']
                z['receiver_win_submission_also_win']+=x['ok'][-1] and not y['ok'][-1] and x['label']['ts'] and not y['label']['ts']
                z['receiver_loss_submission_also_loss']+=y['ok'][-1] and not x['ok'][-1] and y['label']['ts'] and not x['label']['ts']
                z['receiver_win_added_coverage']+=x['ok'][-1] and not any(y['ok'])
                z['receiver_loss_removed_coverage']+=y['ok'][-1] and not any(x['ok'])
    totals={}
    for name in rows[0]['arms']:
        totals[name]=dict(QM=sum(r['arms'][name]['label']['ts'] for r in rows),
                          IM=sum(all(r['arms'][name]['label']['ts'] for r in g) for g in grouped.values()),
                          coverage=sum(any(r['arms'][name]['ok']) for r in rows),
                          checked=sum(bool(r['arms'][name].get('check')) for r in rows))
    reach=Counter()
    for d,g in grouped.items():
        wrong=next((r['tid'] for r in g if not r['arms']['A']['label']['ts']),None)
        f=first.get(d)
        if wrong is not None:
            reach['baseline_failed']+=1
            reach['failed_first_on_initial_turn']+=wrong==0
            reach['possible_before_or_at_first_failure']+=bool(f and f['tid']<=wrong)
        if f:
            reach['exposed']+=1
            reach['exposed_after_first_failure']+=wrong is not None and f['tid']>wrong
            assert all(r['arms'][a]['chosen']==r['arms']['A']['chosen'] for r in g[:f['tid']] for a in ARMS)
            for arm,ref in (('C','B'),('D','B'),('C','D')):
                x=all(r['arms'][arm]['label']['ts'] for r in g)
                y=all(r['arms'][ref]['label']['ts'] for r in g)
                z=pipeline[f'{arm}-{ref}']
                z['dialogue_win']+=x and not y
                z['dialogue_loss']+=y and not x
    pairs=[('C','B'),('C','A'),('C','D'),('D','B'),('B','A'),
           ('C_check','B_check'),('C_check','A'),('C_check','D_check')]
    result=dict(dialogues=len(grouped),turns=len(rows),totals=totals,first=pipeline,reach=reach,
                budget=dict(core=cores,extra={a:cost[a] for a in ('B','C','D')}),
                comparisons={f'{a}-{b}':compare(grouped,a,b) for a,b in pairs})
    write(directory/f'{ds}.json',result)
    write(directory/f'rows_{ds}.json',rows)
    print(ds,panel,json.dumps(result,ensure_ascii=False),flush=True)

if __name__=='__main__':
    directory=HERE/f'{PANEL}_scores'
    directory.mkdir(exist_ok=True)
    with (directory/f'{DS}.lock').open('a') as lock:
        flock(lock.fileno(),LOCK_EX)
        if not (directory/f'{DS}.json').exists():
            run(DS,PANEL)
