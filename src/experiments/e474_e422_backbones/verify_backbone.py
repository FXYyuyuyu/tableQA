"""Apply e422 to both arms and independently re-score the final submissions."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import hashlib
import sys

HERE=Path(__file__).resolve().parent
EXPS=HERE.parent
KEY=sys.argv[1]
SMOKE="--smoke" in sys.argv
sys.path.insert(0,str(EXPS/'e429_final_system'))
from replay import ROOT, predictions, rows, stats, submit
from verify import evaluate
from mtsql.common import db_path
import wta_recovery
wta_recovery.install()

METRICS=('em','ex','ts')


def read(path):
    return json.loads(path.read_text())


def write(path,packet):
    path.write_text(json.dumps(packet,ensure_ascii=False,indent=2)+'\n')


def compare(rows, a, b):
    x, ids=stats.counts(rows,a)
    y, other_ids=stats.counts(rows,b)
    assert ids==other_ids
    turns=Counter(int(r['arms'][a]['final']['ts'])-int(r['arms'][b]['final']['ts']) for r in rows)
    dialogs=Counter(x[:,3]-y[:,3])
    return dict(turns=[turns[1],turns[-1]],dialogues=[dialogs[1],dialogs[-1]],
                paired=stats.difference(x,y,[did for did,db in ids]),
                by_database=stats.difference(x,y,[db for did,db in ids]))


def verify(ds):
    inputs=list(rows('dev',ds))
    refs=read(EXPS/'e429_final_system'/f'paired_{ds}.json')
    folder=HERE / ('evaluation_' + KEY + ('_smoke' if SMOKE else ''))
    evaluation=read(folder/f'paired_{ds}.json')
    variants=[KEY,KEY+'_p1','typed_select']
    assert len(inputs)==len(refs)==len(evaluation)
    sqls={arm:predictions(folder/f'pred_{ds}_{arm}.sql',inputs) for arm in variants}
    histories={arm:None for arm in variants}
    jobs=set()
    paired=[]
    changes=Counter()
    for i,(t,ref,pre) in enumerate(zip(inputs,refs,evaluation)):
        ident=tuple(t[k] for k in ('did','tid','db'))
        assert all(tuple(u[k] for k in ('did','tid','db'))==ident for u in (ref,pre))
        if SMOKE and t['did'] not in ('0','7','13'):
            continue
        result=dict(did=t['did'],tid=t['tid'],db=t['db'],arms={})
        for arm in variants:
            if t['tid']==0:
                histories[arm]=None
            before=sqls[arm][i]
            sql,histories[arm],why=submit(t['q'],before,Path(db_path(ds,t['db'])),histories[arm])
            changed=sql!=before
            if arm=='typed_select':
                assert before==t['sql'] and sql==ref['arms']['full']['sql']
                assert pre['arms'][arm]['slots']==ref['arms']['full']['slots']
                name='qwen8'
            else:
                name=arm
            changes[name]+=changed
            slots=pre['arms'][arm]['slots']
            result['arms'][name]=dict(sql=sql,guard=why,changed=changed,slots=slots,support=sum(slots))
            jobs.add((ds,sql,t['gold'],t['db']))
        paired.append(result)
    with ProcessPoolExecutor(9) as pool:
        labels=dict(pool.map(evaluate,sorted(jobs),chunksize=2))
    if SMOKE:
        selected=[i for i,r in enumerate(inputs) if r['did'] in ('0','7','13')]
        inputs=[inputs[i] for i in selected]
        refs=[refs[i] for i in selected]
        evaluation=[evaluation[i] for i in selected]
    for t,r,ref,pre in zip(inputs,paired,refs,evaluation):
        for name,arm in r['arms'].items():
            arm['final']=labels[ds,arm['sql'],t['gold'],t['db']]
            if not arm['changed']:
                original='typed_select' if name=='qwen8' else name
                assert arm['final']==pre['arms'][original]['final'],(name,ds,t['did'],t['tid'])
        assert r['arms']['qwen8']['final']==ref['arms']['full']['final']
    grouped=defaultdict(list)
    for r in paired:
        grouped[r['did']].append(r)
    report=dict(dialogue_count=len(grouped),turn_count=len(paired),verified_pairs=len(jobs),arms={})
    for arm in [KEY,KEY+'_p1','qwen8']:
        counts=stats.counts(paired,arm)[0].sum(axis=0)
        record=dict(
            qm={m:sum(r['arms'][arm]['final'][m] for r in paired)*100/len(paired) for m in METRICS},
            im={m:sum(all(r['arms'][arm]['final'][m] for r in g) for g in grouped.values())*100/len(grouped)
                for m in METRICS},
            coverage=100*counts[1]/len(paired),mean_chain=100*counts[0]/len(paired),
            correct_turns=int(counts[2]),correct_dialogues=int(counts[3]),guard_changes=changes[arm],
        )
        if arm!='qwen8':
            path=(HERE/('smoke' if SMOKE else ''))/f'pred_{ds}_{arm}.sql'
            path.write_text('\n\n'.join('\n'.join(r['arms'][arm]['sql'] for r in g) for g in grouped.values())+'\n')
            assert predictions(path,inputs)==[r['arms'][arm]['sql'] for r in paired]
            record['sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
        report['arms'][arm]=record
    generation=Counter()
    for file in (HERE/('smoke' if SMOKE else '')/KEY/ds).glob('*.json'):
        for r in read(file):
            generation['chain_turns']+=1
            generation['empty_sql']+=not r['pred_sql'].strip()
            for call in r['requests']:
                generation['requests']+=1
                generation['prompt_shortened']+=call['source_prompt_tokens']!=call['prompt_tokens']
                generation['budget_shortened']+=call['max_tokens']!=call['requested_tokens']
                generation['completion_tokens']+=call['usage']['completion_tokens']
                generation['length_finish']+=call['finish']=='length'
    assert generation['chain_turns']==len(paired)*7
    report['generation']=generation
    report['against_qwen8']=compare(paired,KEY,'qwen8')
    report['against_p1']=compare(paired,KEY,KEY+'_p1')
    write((HERE/('smoke' if SMOKE else ''))/f'paired_{KEY}_{ds}.json',paired)
    print(KEY,ds,{arm:(v['qm']['ts'],v['im']['ts']) for arm,v in report['arms'].items()},flush=True)
    return report


if __name__=='__main__':
    write((HERE/('smoke' if SMOKE else ''))/f'report_{KEY}.json',{ds:verify(ds) for ds in ('sparc','cosql')})
