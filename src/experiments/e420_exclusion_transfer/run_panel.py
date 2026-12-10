from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import sys

OUT=Path(__file__).resolve().parent
EXPS=OUT.parent
sys.path.insert(0,str(EXPS/'e418_exclusion'))
from run import trial, read, write, ROOT, SETS, layout, schema, transcript

NEG=re.compile(r"\b(?:not|no|without|except|never|neither|excluding)\b|n['’]t\b",re.I)
MIRRORS={'sparc':'e147_train_mirror/mirror_ids.json','cosql':'e326_cosql_train_mirror/dialog_ids_600.json'}


def generate_dialog(job):
    ds, did, db, questions, header=job
    previous=''
    for j,q in enumerate(questions):
        name=f'{ds}-{did}-{j}'
        user=header
        if j:
            user+=transcript(questions[:j])+'\nPredicted SQL for preceding question:\n'+(previous or '(unavailable)')+'\n'
        user+=f'User {j+1}: '+q
        trial.generate((name,trial.PLAIN,user))
        previous=read(OUT/'answers'/(name+'.json'))['sql']


def main():
    trial.OUT=OUT
    (OUT/'answers').mkdir(exist_ok=True)
    used={r['db'] for path in (EXPS/'e418_exclusion').glob('panel_*.json') for r in read(path)}
    jobs=[]
    for ds in SETS:
        skip=set(read(EXPS/MIRRORS[ds]))
        fks={v['db_id']:layout(v) for v in read(ROOT/'data'/ds/'tables.json')}
        panel=[]
        for did,d in enumerate(read(ROOT/'data'/ds/'train.json')):
            db=d['database_id']
            qs=[t['utterance'] for t in d['interaction']]
            if did in skip or db in used or not any(map(NEG.search,qs)):
                continue
            header='SQLite schema:\n'+schema(ds,db)[0]+'\nForeign keys: '+fks[db]+'\n'
            jobs.append((ds,did,db,qs,header))
            panel.append(dict(did=did,db=db,questions=qs))
        write(OUT/f'panel_{ds}.json',panel)
        print(ds,len(panel),sum(len(r['questions']) for r in panel),flush=True)
    with ThreadPoolExecutor(32) as pool:
        list(pool.map(generate_dialog,jobs))
    print('complete',flush=True)


if __name__=='__main__':
    main()
