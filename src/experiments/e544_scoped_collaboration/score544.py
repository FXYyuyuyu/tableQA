"""Frozen candidate vote, abstaining collaboration replay, and attribution audits."""
from collections import Counter, defaultdict
from multiprocessing import get_context
import pickle
import sys

DS,PANEL=sys.argv[1:3]
sys.argv=sys.argv[:2]
from run544 import HERE,EXPS,ARMS,DUAL,archive,read,write
from score543 import score,prepare,clean,count_pairs
from semantics import bound,key,predicates,execute,retained,verdict,REFERENCE,user_text
from checks import scope

COMPARISONS = (
    ('text','native'),('fact','native'),('fact','text'),('guard_only','native'),
    ('protected_text','text'),('protected_fact','fact'),
    ('protected_fact','protected_text'),('protected_fact','guard_only'),
    ('protected_fact','native'),('p7','public'),('p1','public'),
    ('concat','public'),('aligned','public'),('aligned','p7'),('aligned','p1'),
    ('aligned','concat'),('aligned','native'))


def witness_switch(ds,db,q,pool,spec,fences):
    if (not spec or not fences or spec['operation']!='ADD' or not REFERENCE.search(user_text(q))
            or spec['location'] not in ('value','display')):
        return None
    chosen=pool['chosen']
    initial, lost=verdict(ds,db,chosen,spec,fences)
    old=bound(ds,db,chosen)
    if old is None or lost is None or (initial=='satisfy' and not lost):
        return None
    prior_result=execute(ds,db,chosen)[1]
    if prior_result is None:
        return None
    eligible={}
    for index, sql in enumerate(pool['slots']):
        now=bound(ds,db,sql)
        passed,missed=verdict(ds,db,sql,spec,fences)
        if now is None or passed!='satisfy' or missed:
            continue
        if spec['location']=='value':
            stable=scope(now,('where',))==scope(old,('where',)) and key(now.expressions)==key(old.expressions)
            before, after = ({key(x) for x in predicates(t)} for t in (old,now))
            valid_delta=before<=after and after-before<=set(lost)|{key(x) for x in predicates(now)
                        if getattr(x,'left',None) is not None and key(x.left) in spec['permitted_fields']}
        else:
            stable=scope(now)==scope(old)
            before,after=({key(x.unalias()) for x in t.expressions} for t in (old,now))
            valid_delta=before<=after and after-before<=set(lost)|set(spec['permitted_fields'])
        if stable and valid_delta:
            stat,sig,_=execute(ds,db,sql)
            if stat=='ok' and sig!=prior_result:
                eligible.setdefault(sig,index)
    return next(iter(eligible.values())) if len(eligible)==1 else None


def run(ds,panel):
    plan=read(HERE/f'plan_{panel}_{ds}.json')
    old=archive(ds,plan)
    traces={did:{a:read(HERE/'rollouts'/panel/ds/f'{did}-{a}.json') for a in ARMS} for did in plan}
    meta=read(EXPS/'e383_baseline_interface'/f'pool_{ds}_scoped_values.json')
    refs=read(EXPS/'e523_compact_roster'/f'rows_full_{ds}.json')
    inputs,jobs=[],set()
    for i,r in enumerate(meta):
        did,tid=r['did'],r['tid']
        if did not in traces:
            continue
        dons=old[did][tid]
        arms={a:list(map(clean,(dons[0]['pred_sql'], traces[did][a][tid]['sql'],dons[6]['pred_sql']))) for a in ARMS}
        inputs.append((i,r,arms))
        jobs.update((ds,s,r['gold'],r['db']) for pool in arms.values() for s in pool)
    assert len(inputs)==sum(len(x['specs']) for x in plan.values())
    # Per-panel writes avoid interference with the other scoring processes.
    score.HERE=HERE/'scores'/panel
    folder=score.HERE/'score_cache'
    folder.mkdir(parents=True,exist_ok=True)
    cache=pickle.loads((score.ARCHIVE/'candidate_cache.pkl').read_bytes())
    for filename in (EXPS/'e543_native_evidence'/'score_cache'/f'prepare_{ds}.pkl',
                     folder/f'prepare_{ds}.pkl'):
        if filename.exists():
            cache.update(pickle.loads(filename.read_bytes()))
    blank=next(v for (_,s,_,_),v in cache.items() if not s and not v['error'])
    cache.update({j:blank for j in jobs if not j[1]})
    if jobs-cache.keys():
        child=get_context('fork').Process(target=prepare,args=(ds,jobs,cache))
        child.start()
        child.join()
        if child.exitcode:
            raise RuntimeError(f'preparation exited {child.exitcode}')
        cache.update(pickle.loads((folder/f'prepare_{ds}.pkl').read_bytes()))
    result=score.select_rows(ds,inputs,jobs,ARMS,cache,{ds:{'S':score.frozen_system()}})
    label_key=lambda r,s:('train',ds,r['db'],s,r['gold'])
    grades={}
    old_labels=EXPS/'e543_native_evidence'/'score_cache'/f'labels_{ds}.pkl'
    if old_labels.exists():
        grades.update(pickle.loads(old_labels.read_bytes()))
    pending=set()
    for row,(i,r,_) in zip(result,inputs):
        assert (r['did'],r['tid'],r['db'])==(refs[i]['did'],refs[i]['tid'],refs[i]['db'])
        for name,v in refs[i]['arms'].items():
            if 'chosen' in v and v['chosen']:
                grades[label_key(r,v['chosen'])]=v['label']
        pending.update(label_key(r,s) for v in row['arms'].values() for s in [v['chosen'],*v['slots']] if s)
    grades.update(score.label(ds,pending-grades.keys()))
    group=defaultdict(list)
    workflow=defaultdict(Counter)
    costs=defaultdict(Counter)
    events=[]
    opportunity=Counter()
    first_seen=defaultdict(lambda: defaultdict(list))
    for row in result:
        did,tid,db=row['did'],row['tid'],row['db']
        spec=plan[did]['specs'][tid]
        row['spec']=spec
        previous=traces[did]['native'][tid-1]['sql'] if tid else ''
        fences=retained(ds,db,previous,spec) if spec else {}
        preceding_correct=bool(group[did] and group[did][-1]['arms']['native']['ok'][1])
        row['common_private_boundary']=fences
        for a in ARMS:
            arm=row['arms'][a]
            score_one=lambda s:grades[label_key(row,s)] if s else score.ZERO
            arm.update(label=score_one(arm['chosen']),ok=[score_one(s)['ts'] for s in arm['slots']])
            traced=traces[did][a][tid]
            archived=old[did][tid]
            prefix_input=sum(x['prompt_tokens'] for k in (0,5,6)
                             if k!=5 or not traced['request'] for x in archived[k]['requests'])
            costs[a].update(calls=3, live_p6=int(bool(traced['request'])),
                            archived_prompt=prefix_input,
                            prompt_p6=traced['usage'].get('prompt_tokens',0),
                            completion_p6=traced['usage'].get('completion_tokens',0),
                            seconds_p6=traced['wall_seconds'])
            if spec and traced['sent']:
                first_seen[a][did].append(tid)
            variant=dict(arm)
            idx=witness_switch(ds,db,row['q'],arm,spec,fences)
            if idx is not None:
                variant=dict(arm,chosen=arm['slots'][idx],label=score_one(arm['slots'][idx]))
                events.append(dict(did=did,tid=tid,arm=a,was=arm['label']['ts'],new=variant['label']['ts']))
            row['arms'][a+'_checked']=variant
        if spec:
            for newer, older in COMPARISONS:
                if newer in DUAL and not spec['p7_intent']:
                    continue
                lhs,rhs=(row['arms'][a] for a in (newer,older))
                p1,p2=(verdict(ds,db,arm['slots'][1],spec,fences) for arm in (lhs,rhs))
                numbers=workflow[f'{newer}-{older}']
                numbers.update(on_message=1,eligible_fence=int(bool(fences)),
                               unknown=int(p1[0]=='unknown' or p2[0]=='unknown'),
                               P6_win=int(lhs['ok'][1] and not rhs['ok'][1]),
                               P6_loss=int(rhs['ok'][1] and not lhs['ok'][1]))
                if p1[0]!='unknown' and p2[0]!='unknown':
                    numbers.update(target_gain=int(p1[0]=='satisfy' and p2[0]=='miss'),
                                   target_loss=int(p1[0]=='miss' and p2[0]=='satisfy'),
                                   fewer_non_target_losses=int(bool(p2[1]) and not p1[1]),
                                   more_non_target_losses=int(bool(p1[1]) and not p2[1]),
                                   protected_from_correct_prior=int(preceding_correct and bool(p2[1]) and not p1[1]),
                                   lost_from_correct_prior=int(preceding_correct and bool(p1[1]) and not p2[1]),
                                   repaired_and_bound=int(lhs['ok'][1] and not rhs['ok'][1] and
                                                         p1[0]=='satisfy' and p2[0]=='miss' and not p1[1]))
            if spec['p7_intent']:
                opportunity.update(dual=1, distinct_sources=int(spec.get('distinct_sources',False)))
                arm=row['arms']
                paired_new=arm['aligned']['ok'][1] and not any(arm[a]['ok'][1] for a in ('p7','p1','public'))
                opportunity.update(combination_only=int(paired_new),
                                   new_cover_combination_only=int(paired_new and not any(arm['native']['ok'])),
                                   selected_combination_only=int(paired_new and not any(arm['native']['ok'])
                                                                and arm['aligned']['label']['ts']))
        group[did].append(row)
    for a, seen in first_seen.items():
        costs[a]['first_error_reached']=sum(
            bool(turns) and any(not row['arms']['native']['label']['ts'] for row in group[did])
            and min(turns)<=next(row['tid'] for row in group[did] if not row['arms']['native']['label']['ts'])
            for did,turns in seen.items())
    totals={}
    for a in (*ARMS,*(a+'_checked' for a in ARMS)):
        ok=[r['arms'][a]['ok'] for r in result]
        totals[a]=dict(QM=sum(r['arms'][a]['label']['ts'] for r in result),
                       IM=sum(all(r['arms'][a]['label']['ts'] for r in dialog) for dialog in group.values()),
                       coverage=sum(map(any,ok)),slot=[sum(t[k] for t in ok) for k in range(3)])
    comparisons={f'{a}-{b}':count_pairs(group,a,b) for a,b in COMPARISONS}
    comparisons.update({f'{a}_checked-{a}':count_pairs(group,a+'_checked',a) for a in ARMS})
    write(HERE/f'rows_{panel}_{ds}.json',result)
    write(HERE/f'results_{panel}_{ds}.json',dict(turns=len(result),dialogues=len(group),totals=totals,
          comparisons=comparisons,workflow=workflow,opportunity=opportunity,costs=costs,selection_switches=events))
    print(ds,panel,totals,opportunity,events,flush=True)

if __name__=='__main__':
    run(DS,PANEL)
