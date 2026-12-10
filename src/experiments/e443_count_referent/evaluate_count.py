from collections import Counter
import importlib.util
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
EXPS=HERE.parent
spec=importlib.util.spec_from_file_location('frozen_count_selector',EXPS/'e437_sort_contract/select_pool.py')
selector=importlib.util.module_from_spec(spec)
spec.loader.exec_module(selector)
sys.path.insert(0,str(EXPS/'e434_field_roles'))
from score_experiments import comparison,prepare,trial

def read(p):
    return json.loads(p.read_text())

def main():
    arms=('hard','meaning','contrast')
    for a in arms:
        selector.main(HERE/a)
    report={}
    for ds in ('sparc','cosql'):
        by_arm={a:prepare(ds,HERE/a,'pool') for a in arms}
        cases=read(HERE/f'cases_{ds}.json')
        dbs={r['db'] for r in by_arm['hard']}
        assert all(len(trial.fixtures(db))==40 for db in dbs)
        output=[]
        events=[]
        for i,r in enumerate(by_arm['hard']):
            key=(r['did'],r['tid'],r['db'])
            row=dict(did=key[0],tid=key[1],db=key[2],q=r['q'],gold=r['gold'],labels=dict(base=r['labels']['base']),
                     choices=dict(base=r['choices']['base']))
            for a in arms:
                t=by_arm[a][i]
                assert (t['did'],t['tid'],t['db'])==key and t['labels']['base']==r['labels']['base']
                row['labels'][a]=t['labels']['pool']
                row['choices'][a]=t['choices']['pool']
                if cs:=t['info'].get('candidate_sql'):
                    flags={k:[trial.labels(('train',ds,r['db'],sql,r['gold']))[1]['ts'] for sql in v] for k,v in cs.items()}
                    events.append(dict(did=key[0],tid=key[1],db=key[2],arm=a,q=r['q'],flags=flags,selected=row['labels'][a]['ts']))
            output.append(row)
        summary={}
        for a,b in [(a,'base') for a in arms]+[('contrast','hard'),('contrast','meaning'),('meaning','hard')]:
            p=comparison(output,a,b)
            p['flips']=[dict(did=r['did'],tid=r['tid'],db=r['db'],q=r['q'],win=r['labels'][a]['ts']) for r in output if r['labels'][a]['ts']!=r['labels'][b]['ts']]
            summary[a+'-'+b]=p
        slots={}
        for a in arms:
            changes=[e for e in events if e['arm']==a]
            proposals=[r for r in cases if r['arm']==a]
            slots[a]=dict(proposed=len(proposals),adopted=sum(r['after']!=r['before'] for r in proposals),
                proposed_turns=len({(r['did'],r['tid']) for r in proposals}),proposal_databases=len({r['db'] for r in proposals}),
                slot_wins=sum(sum(x and not y for x,y in zip(e['flags']['pool'],e['flags']['base'])) for e in changes),
                slot_losses=sum(sum(y and not x for x,y in zip(e['flags']['pool'],e['flags']['base'])) for e in changes),
                new_coverage=sum(any(e['flags']['pool']) and not any(e['flags']['base']) for e in changes),
                lost_coverage=sum(any(e['flags']['base']) and not any(e['flags']['pool']) for e in changes))
        report[ds]=dict(dialogues=len({r['did'] for r in output}),turns=len(output),dbs=len(dbs),pairs=summary,slots=slots)
        (HERE/f'paired_{ds}.json').write_text(json.dumps(output,ensure_ascii=False))
        (HERE/f'candidate_outcomes_{ds}.json').write_text(json.dumps(events,ensure_ascii=False))
        print(ds,slots,flush=True)
    report['requests']=dict(Counter(read(f)['kind'] for f in (HERE/'requests').glob('*.json')))
    (HERE/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=='__main__':
    main()
