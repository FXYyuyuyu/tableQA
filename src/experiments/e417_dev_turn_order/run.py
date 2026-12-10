from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import sys

OUT = Path(__file__).resolve().parent
EXPS = OUT.parent
sys.path.insert(0, str(EXPS/'e415_paired_scope'))
import trial
from trial import ROOT, SETS, layout, read, schema, transcript, write

GATE = re.compile(r'\b(?:their|theirs|them|those|these|they)\b', re.I)
ARMS = ('last_sql','last_question')


def main():
    trial.OUT = OUT
    (OUT/'answers').mkdir(exist_ok=True)
    tasks=[]
    audit=read(EXPS/'e394_budget_audit/audit_report.json')
    for ds in SETS:
        run = audit['datasets'][ds]['runs'][0]['run']
        with (ROOT/'src/runs'/run/'traces.jsonl').open() as file:
            steps={(str(r['dialog_id']),r['turn_id']):r for r in map(json.loads,file)}
        fks={v['db_id']:layout(v) for v in read(ROOT/'data'/ds/'tables.json')}
        selected=[]
        for i,d in enumerate(read(ROOT/'data'/ds/'dev.json')):
            db=d['database_id']
            header='SQLite schema:\n'+schema(ds,db)[0]+'\nForeign keys: '+fks[db]+'\n'
            qs=[]
            for j,t in enumerate(d['interaction']):
                qs.append(t['utterance'])
                if not j or not GATE.search(qs[-1]):
                    continue
                row=steps[str(i),j-1]
                assert (row['db_id'],row['question'])==(db,qs[-2])
                prev=row['pred_sql'] or '(unavailable)'
                history='\nPredicted SQL for preceding question:\n'+prev
                a=header+transcript(qs)+history
                b=header+transcript(qs[:-1])+history+f'\nUser {j+1}: '+qs[-1]
                for arm,prompt in zip(ARMS,(a,b)):
                    tasks.append((f'{ds}-{i}-{j}-{arm}',trial.PLAIN,prompt))
                selected.append([str(i),j])
        write(OUT/f'panel_{ds}.json',selected)
        print(ds,len(selected),flush=True)
    with ThreadPoolExecutor(28) as pool:
        list(pool.map(trial.generate,tasks))
    print('complete',len(tasks),flush=True)


if __name__=='__main__':
    main()
