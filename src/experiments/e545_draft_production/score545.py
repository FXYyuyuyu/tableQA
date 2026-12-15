"""Blind production freeze followed by component audit and frozen SQL selection."""
from collections import Counter,defaultdict
from itertools import combinations
from math import log
from multiprocessing import get_context
from pathlib import Path
import hashlib
import json
import pickle
import statistics
import sys

DS=sys.argv[1]
sys.argv=sys.argv[:2]
from run545 import ARMS,HERE,EXPS,SLOTS,archive,read,write
from drafts545 import (draft,interface,operation_parts,relation_parts,parsed,op_on_reference,rel_tree,
                       execute,declared_object,outer_tables,keys_for,normalized_keys)
from score543 import score,prepare,clean,count_pairs

POOLS={'native':('p1','p6','p7'),**ARMS}
TYPES={'r':'rel','o':'ops','j':'req','j1':'req','j6':'req'}
RAW_MODEL_PATH=HERE/'requests'


def summary_component(cell,reference,ds,db):
    rel=rel_tree(ds,db,cell) if cell['kind']!='ops' else None
    ops=op_on_reference(ds,db,cell,reference) if cell['kind']!='rel' else None
    wanted_rel,wanted_ops=relation_parts(reference),operation_parts(reference)
    target=declared_object(cell)
    keys=normalized_keys(cell)
    sound_key=bool(target and target in outer_tables(rel) and keys and keys==keys_for(ds,db,target)) if rel is not None else False
    rel_ok=bool(rel is not None and relation_parts(rel)==wanted_rel)
    ops_ok=bool(ops is not None and operation_parts(ops)==wanted_ops)
    target_bound=bool(target and reference is not None and target in outer_tables(reference))
    return dict(rel=rel_ok,ops=ops_ok,
                rel_available=rel is not None,ops_available=ops is not None,
                key_bound=sound_key,target_bound=target_bound,
                complete_rel=rel_ok and sound_key,complete_ops=ops_ok and target_bound,
                joined=rel_ok and ops_ok,joint_with_key=rel_ok and ops_ok and sound_key and target_bound,
                self_contained=bool(cell.get('request') and cell['request']!='?'))


def change_proxy(kind,before,after,turn):
    if after is None:
        return None
    if not turn:
        return 'RESET'
    if before is None:
        return None
    old_rel,new_rel=map(relation_parts,(before,after))
    old_ops,new_ops=map(operation_parts,(before,after))

    def edit(original,updated):
        x,y=set(original),set(updated)
        if x==y:
            return 'KEEP'
        if x<y:
            return 'ADD'
        if y<x:
            return 'REMOVE'
        return 'REPLACE' if len(x-y)==len(y-x)==1 else None

    r=edit(old_rel[2],new_rel[2]) if old_rel[:2]==new_rel[:2] and old_rel[3]==new_rel[3] else None
    o=edit(old_ops[0],new_ops[0]) if old_ops[1:]==new_ops[1:] else ('REPLACE' if
           sum(a!=b for a,b in zip(old_ops,new_ops))==1 and old_ops[0]==new_ops[0] else None)
    if kind=='rel':
        return r
    if kind=='ops':
        return o
    if r and o and (r==o or 'KEEP' in (r,o)):
        return r if o=='KEEP' else o
    return None


def build_audit(ds,panel,archive_traces):
    """Freeze composition using draft strings, schema and execution only."""
    traces={}
    for did,questions in panel.items():
        allslots={k:read(HERE/'rollouts'/ds/f'{did}-{k}.json') for k in SLOTS}
        report=[]
        for tid,q in enumerate(questions):
            db=q['db']
            states={}
            for k,path in allslots.items():
                node=path[tid]
                raw=read(RAW_MODEL_PATH/ds/f"{node['request']}.json")
                unit=draft(raw['text'],TYPES[k],k,tid)
                states[k]=unit
            candidates={a:{} for a in ARMS}
            object_only={a:{} for a in ARMS}
            for a,slots in ARMS.items():
                for source in slots:
                    for second in slots:
                        if source==second:
                            continue
                        sql=interface(ds,db,states[source],states[second])
                        if sql:
                            candidates[a][f'{source}+{second}']=sql
                        else:
                            candidate=interface(ds,db,states[source],states[second],require_key=False)
                            if candidate:
                                object_only[a][f'{source}+{second}']=candidate
            native=archive_traces[did][tid]
            raw={k:clean(allslots[k][tid]['sql']) for k in SLOTS}
            raw.update({f'p{k+1}':clean(native[k]['pred_sql'] or '') for k in (0,5,6)})
            report.append(dict(did=did,tid=tid,db=db,units=states,compositions=candidates,
                               object_only=object_only,sqls=raw))
        traces[did]=report
    plan=HERE/f'audit_input_{ds}.json'
    write(plan,traces)
    digest=hashlib.sha256(plan.read_bytes()).hexdigest()
    (HERE/f'audit_input_{ds}.sha256').write_text(digest+'\n')
    return traces


def run(ds):
    panel=read(HERE/f'plan_{ds}.json')
    archive_traces=archive(ds,panel)
    audit=build_audit(ds,panel,archive_traces)
    gold_rows=read(EXPS/'e383_baseline_interface'/f'pool_{ds}_scoped_values.json')
    inputs,jobs=[],set()
    extra=set()
    for idx,row in enumerate(gold_rows):
        did,tid,db=row['did'],row['tid'],row['db']
        if did not in audit:
            continue
        survey=audit[did][tid]
        pools={a:[survey['sqls'][k] for k in slots] for a,slots in POOLS.items()}
        inputs.append((idx,row,pools))
        jobs.update((ds,s,row['gold'],db) for pool in pools.values() for s in pool)
        extra.update(('train',ds,db,sql,row['gold']) for pairs in survey['compositions'].values()
                     for sql in pairs.values())
        extra.update(('train',ds,db,sql,row['gold']) for pairs in survey['object_only'].values()
                     for sql in pairs.values())
    assert len(inputs)==sum(map(len,panel.values()))
    score.HERE=HERE
    dest=HERE/'score_cache'
    dest.mkdir(exist_ok=True)
    cache=pickle.loads((score.ARCHIVE/'candidate_cache.pkl').read_bytes())
    for p in (EXPS/'e543_native_evidence'/'score_cache'/f'prepare_{ds}.pkl',dest/f'prepare_{ds}.pkl'):
        if p.exists():
            cache.update(pickle.loads(p.read_bytes()))
    missing_item=next(v for (_,sql,_,_),v in cache.items() if not sql and not v['error'])
    cache.update({j:missing_item for j in jobs if not j[1]})
    if jobs-cache.keys():
        child=get_context('fork').Process(target=prepare,args=(ds,jobs,cache))
        child.start()
        child.join()
        if child.exitcode:
            raise RuntimeError(f'candidate preparation failed ({child.exitcode})')
        cache.update(pickle.loads((dest/f'prepare_{ds}.pkl').read_bytes()))
    system=score.frozen_system()
    selected=score.select_rows(ds,inputs,jobs,tuple(POOLS),cache,{ds:{'S':system}})
    grades={}
    label_key=lambda row,sql: ('train',ds,row['db'],sql,row['gold'])
    for row in selected:
        extra.update(label_key(row,s) for a in row['arms'].values() for s in [*a['slots'],a['chosen']] if s)
    for p in (EXPS/'e543_native_evidence'/'score_cache'/f'labels_{ds}.pkl',dest/f'labels_{ds}.pkl'):
        if p.exists():
            grades.update(pickle.loads(p.read_bytes()))
    grades.update(score.label(ds,extra-grades.keys()))

    arms=defaultdict(Counter)
    skill=defaultdict(Counter)
    complementary=defaultdict(Counter)
    prompts=defaultdict(Counter)
    latencies=defaultdict(list)
    pairs=defaultdict(Counter)
    grouped=defaultdict(list)
    cases=[]
    for row in selected:
        did,tid,db=row['did'],row['tid'],row['db']
        survey=audit[did][tid]
        reference=parsed(ds,db,row['gold'])
        row['drafts']={}
        row['new_cover']={}
        for k,unit in survey['units'].items():
            grade=summary_component(unit,reference,ds,db)
            row['drafts'][k]=dict(unit=unit,**grade)
            n=skill[k]
            prior=parsed(ds,db,grouped[did][-1]['gold']) if tid else None
            action=change_proxy(unit['kind'],prior,reference,tid)
            n.update(parsed=int(unit['parsed']),before_sql=int(unit['before_sql']),
                     change_testable=int(action is not None),
                     change_matches=int(action is not None and action==unit['change']),
                     **{f'draft_{k}':int(v) for k,v in grade.items()})
        for a,slots in POOLS.items():
            result=row['arms'][a]
            def grade(sql):
                return grades[label_key(row,sql)] if sql else score.ZERO
            marks=[grade(s)['ts'] for s in result['slots']]
            result.update(ok=marks,label=grade(result['chosen']))
            good=result['label']['ts']
            counts=arms[a]
            counts.update(QM=int(good),coverage=int(any(marks)))
            signatures=[]
            local={}
            for i,(slot,sql,ok) in enumerate(zip(slots,result['slots'],marks)):
                tree=parsed(ds,db,sql)
                relation=bool(reference is not None and tree is not None and relation_parts(tree)==relation_parts(reference))
                operation=bool(reference is not None and tree is not None and operation_parts(tree)==operation_parts(reference))
                local[slot]=dict(rel=relation,ops=operation)
                counts[f'slot_{i}']+=ok
                counts[f'unique_{i}']+=ok and sum(marks)==1
                skill[f'{a}/{slot}'].update(sql_rel=int(relation),sql_ops=int(operation),
                                             sql_joint=int(relation and operation),reference=int(reference is not None))
                signature=system.exq(sql,db) if sql else None
                signatures.append(signature['sig'] if signature is not None else None)
            if a!='native':
                for domain in ('rel','ops'):
                    on=[s for s in slots if row['drafts'][s][domain]]
                    if len(on)==1:
                        skill[f'{a}/{on[0]}'][f'unique_correct_draft_{domain}']+=1
                if a=='hetero':
                    notes=row['drafts']
                    both=notes['r']['rel'] and notes['o']['ops']
                    different=both and not local['o']['rel'] and not local['r']['ops']
                    complementary['hetero/r+o'].update(
                        both_components_correct=int(both),
                        independently_missing=int(different),
                        independent_all_wrong=int(different and not any(marks)))
                for (sources,sql) in survey['compositions'][a].items():
                    one,two=sources.split('+')
                    c=complementary[f'{a}/{sources}']
                    correct=grade(sql)['ts']
                    notes=row['drafts']
                    strict=notes[one]['rel'] and notes[two]['ops'] and not local[two]['rel'] and not local[one]['ops']
                    c.update(compatible=1,correct=int(correct),all_wrong=int(not any(marks)),
                             new_cover=int(correct and not any(marks)),
                             structural_complement=int(strict),strict_and_correct=int(strict and correct))
                    if correct and not any(marks):
                        row['new_cover'].setdefault(a,[]).append(sources)
                    if (a=='hetero' and sources=='r+o' and correct and not any(marks)) or strict and correct:
                        cases.append(dict(did=did,tid=tid,db=db,arm=a,sources=sources,strict=strict,
                                          query=sql,original_all_wrong=not any(marks)))
                for sources,sql in survey['object_only'][a].items():
                    counter=complementary[f'{a}/{sources}']
                    c=grade(sql)['ts']
                    counter.update(object_only=1,object_only_correct=int(c),
                                   object_only_new_cover=int(c and not any(marks)))
                    if a=='hetero' and sources=='r+o' and c:
                        independent=(row['drafts']['r']['rel'] and row['drafts']['o']['ops'] and
                                     not local['o']['rel'] and not local['r']['ops'])
                        if independent or not any(marks):
                            cases.append(dict(did=did,tid=tid,db=db,arm=a,sources=sources,
                                              strict=independent,object_only=True,query=sql,
                                              original_all_wrong=not any(marks)))
            cluster=Counter(s for s in signatures if s is not None)
            alive=sum(cluster.values())
            if alive:
                counts.update(entropy=-sum(v/alive*log(v/alive) for v in cluster.values()),valid=1)
            for i,j in combinations(range(3),2):
                p=pairs[f'{a}/{slots[i]}+{slots[j]}']
                err1,err2=not marks[i],not marks[j]
                p.update(n=1,error1=int(err1),error2=int(err2),joint_error=int(err1 and err2),
                         same_wrong=int(err1 and err2 and signatures[i] is not None and signatures[i]==signatures[j]))
        grouped[did].append(row)
    for did in panel:
        for k in SLOTS:
            for tr in read(HERE/'rollouts'/ds/f'{did}-{k}.json'):
                prompts[k].update(requests=1,prompt=tr['usage']['prompt_tokens'],
                                  output=tr['usage']['completion_tokens'])
                latencies[k].append(tr['wall_seconds'])
        for tid in range(len(panel[did])):
            for k in (0,5,6):
                old=archive_traces[did][tid][k]
                prompts[f'p{k+1}'].update(requests=len(old['requests']),
                                           prompt=sum(q['prompt_tokens'] for q in old['requests']))
                latencies[f'p{k+1}'].append(old['latency_s'])
    reach=defaultdict(Counter)
    for dialogue in grouped.values():
        for a in POOLS:
            failures=[row for row in dialogue if not row['arms'][a]['label']['ts']]
            arms[a]['IM']+=not failures
            if not failures or a=='native':
                continue
            choices=lambda r: bool(r['new_cover'].get(a))
            r=reach[a]
            r.update(failed=1,first_error_new_coverage=int(choices(failures[0])),
                     fully_recoverable_new_pool=int(any(choices(x) for x in failures) and
                            all(any(x['arms'][a]['ok']) or choices(x) for x in failures)),
                     first_error_covered_after_composition=int(any(failures[0]['arms'][a]['ok']) or choices(failures[0])))
    for p in pairs.values():
        n,x,y,z=p['n'],p['error1'],p['error2'],p['joint_error']
        divisor=x*(n-x)*y*(n-y)
        p['phi']=(n*z-x*y)/divisor**0.5 if divisor else None
    for a,c in arms.items():
        c['mean_entropy']=c['entropy']/c['valid'] if c['valid'] else 0
    def costs(slots):
        return dict(calls=sum(prompts[s]['requests'] for s in slots),
                    prompt=sum(prompts[s]['prompt'] for s in slots),
                    output=sum(prompts[s]['output'] for s in slots) if 'p1' not in slots else None,
                    recorded_slot_seconds_median=statistics.median([v for s in slots for v in latencies[s]]))
    payload=dict(dialogues=len(panel),turns=len(selected),reference_parsed=sum(parsed(ds,r['db'],r['gold']) is not None for r in selected),
                 arms=arms,skills=skill,complements=complementary,pairs=pairs,
                 reach=reach,costs={a:costs(s) for a,s in POOLS.items()},cases=cases,
                 contrasts={f'{a}-{b}':count_pairs(grouped,a,b) for a,b in
                            [('hetero','native'),('hetero','homo'),('homo','native')]})
    write(HERE/f'scored_rows_{ds}.json',selected)
    write(HERE/f'results_{ds}.json',payload)
    print(ds,arms,complementary,reach,flush=True)


if __name__=='__main__':
    run(DS)
