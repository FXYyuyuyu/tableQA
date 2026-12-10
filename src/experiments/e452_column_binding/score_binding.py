from pathlib import Path
import sys,json
HERE=Path(__file__).resolve().parent
if sys.argv[1]=='select':
    sys.path.insert(0,str(HERE.parent/'e437_sort_contract'))
    from select_pool import main
    main(HERE)
else:
    sys.path.insert(0,str(HERE.parent/'e434_field_roles'))
    from score_experiments import comparison,prepare,trial
    out={}
    for ds in ('sparc','cosql'):
        rows=prepare(ds,HERE,'pool');events=[]
        for r in rows:
            if cs:=r['info'].get('candidate_sql'):
                flags={a:[trial.labels(('train',ds,r['db'],s,r['gold']))[1]['ts'] for s in values] for a,values in cs.items()}
                events.append(dict(did=r['did'],tid=r['tid'],q=r['q'],flags=flags))
        out[ds]=dict(final=comparison(rows,'pool','base'),events=events)
    trial.di.write(HERE/'report.json',out)
