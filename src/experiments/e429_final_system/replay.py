"""Replay the final submission stage separately on each paper control."""
from collections import Counter, defaultdict
import hashlib
import importlib.util
from pathlib import Path
import pickle
import sys

OUT = Path(__file__).resolve().parent
EXPS = OUT.parent
BASE = EXPS/'e396_dev_history'
sys.path.insert(0,str(EXPS/'e422_observed_exclusion'))
from guard import submit
sys.path.insert(0,str(EXPS/'e418_exclusion'))
from run import ROOT, read, rows, write
spec = importlib.util.spec_from_file_location('scope_labels',EXPS/'e418_exclusion/score.py')
scoring = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scoring)
spec = importlib.util.spec_from_file_location('paired_estimates',BASE/'summarize.py')
stats = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stats)


def predictions(path, inputs):
    blocks = path.read_text().strip('\n').split('\n\n')
    groups = defaultdict(list)
    for r in inputs: groups[r['did']].append(r)
    assert len(groups) == len(blocks), path
    out=[]
    for group, block in zip(groups.values(),blocks):
        sqls=block.splitlines()
        assert len(sqls)==len(group), path
        out.extend(sqls)
    return out


def assemble(ds, cache):
    inputs = list(rows('dev',ds))
    records = [dict(did=r['did'],tid=r['tid'],db=r['db'],arms={}) for r in inputs]
    def register(name, sqls, slots, labels=None, use_guard=True):
        assert len(sqls)==len(slots)==len(records)
        state=None
        for i,(r,sql,flags) in enumerate(zip(inputs,sqls,slots)):
            if r['tid']==0: state=None
            chosen,reason=sql,'disabled'
            if use_guard:
                path=ROOT/'data'/ds/'database'/r['db']/(r['db']+'.sqlite')
                chosen,state,reason=submit(r['q'],sql,path,state)
            gold=' '.join(r['gold'].strip('\t ;').split())
            label=labels[i] if labels and chosen==sql else cache.get((ds,chosen or 'SELECT *',gold,r['db']))
            if label is None:
                label=scoring.label('dev',ds,r['db'],chosen,r['gold'])
            arm=dict(sql=chosen,final=label,slots=flags,support=sum(flags),guard=reason)
            records[i]['arms'][name]=arm

    def archived(folder,modes):
        data=read(folder/f'paired_{ds}.json')
        assert [(r['did'],r['tid'],r['db']) for r in data]==[(r['did'],r['tid'],r['db']) for r in records]
        for new,old in modes.items():
            sqls=predictions(folder/f'pred_{ds}_{old}.sql',inputs)
            register(new,sqls,[r['arms'][old]['slots'] for r in data],[r['arms'][old]['final'] for r in data])

    archived(BASE/'sampling',dict(full='typed_select',sc7='sc7',sc8='sc8'))
    frozen=read(EXPS/'e422_observed_exclusion'/f'paired_dev_{ds}.json')
    assert all(row['arms']['full']['sql']==orig['sql'] and row['arms']['full']['final']==orig['after']
               for row,orig in zip(records,frozen))
    flags=[row['arms']['full']['slots'] for row in records]
    register('no_scope',[r['sql'] for r in inputs],flags,[r['labels'] for r in inputs],False)
    repair_flags=[bits.copy() for bits in flags]
    changes=read(EXPS/'e393_repair_contribution'/f'candidate_changes_{ds}.json')
    index={(r['did'],r['tid']):i for i,r in enumerate(records)}
    for c in changes:
        i=index[c['did'],c['tid']]
        assert repair_flags[i][c['slot']]==c['after_labels']['ts']
        repair_flags[i][c['slot']]=c['before_labels']['ts']
    register('no_repair',predictions(EXPS/'e393_repair_contribution'/f'pred_{ds}_no_repair.sql',inputs),repair_flags)
    picks=read(EXPS/'e402_selector_ablation'/f'choices_{ds}.json')
    assert [(t['did'],t['tid'],t['db']) for t in picks]==[(t['did'],t['tid'],t['db']) for t in inputs]
    for name in picks[0]['variants']:
        sqls=[p['variants'][name]['submitted'] for p in picks]
        register(name, sqls, [[f[0]] for f in flags] if name=='p1' else flags)
    archived(BASE/'history',dict(independent='independent',shared='shared_all'))
    archived(BASE/'frozen_ref',dict(selective='frozen_ref'))
    archived(BASE/'scale',dict(q4b='q4b',q8b='q8b',q14b='q14b'))
    archived(BASE/'rescue',dict(rescue='rescue'))
    archived(BASE/'parser_replay',dict(compatibility='compatibility'))
    archived(EXPS/'e424_chain_contribution/evaluation',{f'without_p{i}':f'without_p{i}' for i in range(1,8)})
    assert all(r['arms']['q8b']==r['arms']['independent'] for r in records)
    return records


def report(records):
    modes=list(records[0]['arms'])
    result={}
    grouped=defaultdict(list)
    for r in records: grouped[r['did']].append(r)
    for name in modes:
        correct=[r['arms'][name]['final'] for r in records]
        values=[sum(f[k] for f in correct)/len(correct)*100 for k in ('em','ex','ts')]
        values.extend(sum(all(r['arms'][name]['final'][k] for r in g) for g in grouped.values())/len(grouped)*100 for k in ('em','ex','ts'))
        a,ids=stats.counts(records,name)
        result[name]=dict(six=values,coverage=100*a[:,1].sum()/len(records),mean=100*a[:,0].sum()/len(records))
    pairs=[('full',m) for m in ['sc7','no_repair','no_scope','text','fixed_group',*[f'without_p{i}' for i in range(1,8)]]]
    pairs.extend([('execution','text'),('valid_text','text'),('selective','full'),('shared','independent'),('rescue','independent'),('compatibility','independent')])
    comparisons={}
    for new,base in pairs:
        a,ids=stats.counts(records,new)
        b,ids_b=stats.counts(records,base)
        assert ids==ids_b
        by_turn=Counter(int(r['arms'][new]['final']['ts'])-int(r['arms'][base]['final']['ts']) for r in records)
        by_dialogue=Counter(a[:,3]-b[:,3])
        comparisons[new+'-'+base]=dict(turns=[by_turn[1],by_turn[-1]],dialogs=[by_dialogue[1],by_dialogue[-1]],
            intervals=stats.difference(a,b,[did for did,_ in ids]),database=stats.difference(a,b,[db for _,db in ids]))
    diag=Counter()
    first_cases=[]
    for g in grouped.values():
        arms=[r['arms']['full'] for r in g]
        ok=[a['final']['ts'] for a in arms]
        fixed=any(all(bits) for bits in zip(*(a['slots'] for a in arms)))
        switch=not fixed and all(a['support'] for a in arms)
        diag.update(dialogues=1,first_correct=ok[0],success=all(ok),need_switch=switch,converted_switch=switch and all(ok),
                    missed_fixed=fixed and not all(ok),only_first=not ok[0] and all(ok[1:]))
        if not ok[0] and all(ok[1:]) and arms[0]['support']:
            first_cases.append(g[0]['did'])
    return dict(arms=result,pairs=comparisons,diagnosis=diag,missed_covered_first=first_cases)


if __name__=='__main__':
    cache={}
    for folder in [EXPS/'e393_repair_contribution', BASE/'history']:
        work=pickle.loads((folder/'work_cache.pkl').read_bytes())
        cache.update({k[1]:v['value'] for k,v in work.items() if k[0]=='label' and not v['error']})
        del work
    results={}
    for ds in ('sparc','cosql'):
        records=assemble(ds,cache)
        results[ds]=report(records)
        write(OUT/f'paired_{ds}.json',records)
        pred=OUT/f'pred_{ds}.sql'
        lines=[]
        for i,r in enumerate(records):
            if i and r['tid']==0:lines.append('')
            lines.append(r['arms']['full']['sql'])
        pred.write_text('\n'.join(lines)+'\n')
        assert predictions(pred,records)==[r['arms']['full']['sql'] for r in records]
        results[ds]['submission_sha256']=hashlib.sha256(pred.read_bytes()).hexdigest()
        print(ds,results[ds]['arms']['full'],flush=True)
    write(OUT/'report.json',results)
