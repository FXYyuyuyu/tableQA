"""Exploratory literal broadening of the GROUP BY rule after zero cue-gated triggers."""
from contextlib import closing
from pathlib import Path
import sqlite3,sys,json
HERE=Path(__file__).resolve().parent
OUT=HERE/'broad_group'
if __name__=='__main__':
    stage=sys.argv[1]
    OUT.mkdir(exist_ok=True)
    if stage=='generate':
        from repair import grouping,EXPS,ROOT
        for ds in ('sparc','cosql'):
            changes=[]
            for d in map(json.loads,(EXPS/'e392_history_factorial'/f'dialogs_{ds}.jsonl').open()):
                db=d['db'];path=ROOT/'data'/ds/'database'/db/(db+'.sqlite')
                with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)) as con:
                    for j,t in enumerate(d['turns']):
                        for k,c in enumerate(t['arms']['independent']['chains']):
                            raw=c['pred_sql']
                            if raw and (new:=grouping(raw,c['question'],con,False)):
                                changes.append(dict(did=d['did'],tid=j,db=db,slot=k,before=raw,after=new,q=c['question']))
            (OUT/f'candidates_{ds}.json').write_text(json.dumps(dict(changes=changes)))
            print(ds,len(changes),flush=True)
    elif stage=='select':
        sys.path.insert(0,str(HERE.parent/'e437_sort_contract'))
        from select_pool import main
        main(OUT)
    else:
        sys.path.insert(0,str(HERE.parent/'e434_field_roles'))
        from score_experiments import prepare,comparison,trial
        report={}
        for ds in ('sparc','cosql'):
            rows=prepare(ds,OUT,'pool');events=[]
            for r in rows:
                if cs:=r['info'].get('candidate_sql'):
                    flags={a:[trial.labels(('train',ds,r['db'],s,r['gold']))[1]['ts'] for s in seq] for a,seq in cs.items()}
                    events.append(dict(did=r['did'],tid=r['tid'],db=r['db'],q=r['q'],flags=flags))
            report[ds]=dict(final=comparison(rows,'pool','base'),events=events)
        trial.di.write(OUT/'report.json',report)
