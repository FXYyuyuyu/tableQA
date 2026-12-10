from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import sys
OUT=Path(__file__).resolve().parent/'new_panel'
EXPS=OUT.parent.parent
sys.path.insert(0,str(EXPS/'e420_exclusion_transfer'))
import run_panel as source
from run_panel import ROOT, SETS, read, write, schema, layout, MIRRORS

WORDS=re.compile(r'\b(remaining|other|outside|only|instead|lack|lacks|apart|besides|missing|different|zero|else|but)\b',re.I)

if __name__=='__main__':
    (OUT/'answers').mkdir(parents=True,exist_ok=True)
    source.OUT=source.trial.OUT=OUT
    used={r['db'] for p in (EXPS/'e418_exclusion').glob('panel_*.json') for r in read(p)}
    used.update(r['db'] for p in (EXPS/'e421_exclusion_history').glob('paired_transfer_*_carry.json') for r in read(p) if r['changed'])
    tasks=[]
    for ds in SETS:
        skip=set(read(EXPS/MIRRORS[ds]))|{r['did'] for r in read(EXPS/f'e420_exclusion_transfer/panel_{ds}.json')}
        fks={v['db_id']:layout(v) for v in read(ROOT/'data'/ds/'tables.json')}
        panel=[]
        for did,d in enumerate(read(ROOT/'data'/ds/'train.json')):
            db=d['database_id']
            qs=[t['utterance'] for t in d['interaction']]
            if did in skip or db in used or not any(map(WORDS.search,qs)):
                continue
            tasks.append((ds,did,db,qs,'SQLite schema:\n'+schema(ds,db)[0]+'\nForeign keys: '+fks[db]+'\n'))
            panel.append(dict(did=did,db=db,questions=qs))
        write(OUT/f'panel_{ds}.json',panel)
    with ThreadPoolExecutor(32) as pool:
        list(pool.map(source.generate_dialog,tasks))
    sys.path.insert(0,str(EXPS/'e420_exclusion_transfer'))
    import score_panel
    score_panel.OUT=OUT
    score_panel.main()
