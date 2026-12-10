from pathlib import Path
import sys
import json
from collections import defaultdict,Counter
from functools import lru_cache
import numpy as np
import sqlglot
from sqlglot import exp

OUT=Path(__file__).resolve().parent
EXPS=OUT.parent
sys.path.insert(0,str(EXPS/'e404_blind_followup'))
from evaluate import truth,compare


@lru_cache(None)
def key(sql):
    try:
        parsed=sqlglot.parse(sql,read='sqlite')
        if len(parsed)==1 and isinstance(parsed[0],exp.Query):
            return parsed[0].sql(dialect='sqlite',normalize=True)
    except (ValueError,sqlglot.errors.SqlglotError):
        pass


def read(path):
    return json.loads(path.read_text())


if __name__=='__main__':
    result={}
    for ds in ('sparc','cosql'):
        src=EXPS/'e396_dev_history/scale'
        rows=read(src/f'paired_{ds}.json')
        pred={a:[s for s in (src/f'pred_{ds}_{a}.sql').read_text().splitlines() if s.strip()]
              for a in ('typed_select','q4b','q14b')}
        old=[s for s in (EXPS/'e358_select_fullstack'/f'pred_{ds}_typed_select.sql').read_text().splitlines() if s.strip()]
        assert old==pred['typed_select'] and all(len(v)==len(rows) for v in pred.values())
        pool=read(EXPS/'e273_select_train'/f'cache_dev_e335ng_{ds[0]}.json')
        groups=defaultdict(list)
        submitted=[]
        counts=defaultdict(Counter)
        for i,(r,t) in enumerate(zip(rows,pool)):
            assert (r['did'],r['tid'],r['db'])==(t['did'],t['tid'],t['db'])
            new=key(pred['q14b'][i])
            agree=new is not None and new==key(pred['q4b'][i]) and new!=key(old[i])
            corroborated=agree and any(key(c['sql'])==new for c in t['cands'][:7])
            event=dict(did=r['did'],tid=r['tid'],db=r['db'])
            for a,active in [('base',False),('corroborated',corroborated),('agree',agree)]:
                route='q14b' if active else 'typed_select'
                event[a]=r['arms'][route]['final']
                counts[a]['switch']+=bool(active)
                counts[a]['won']+=event[a]['ts'] and not event['base']['ts']
                counts[a]['lost']+=not event[a]['ts'] and event['base']['ts']
                event[a+'_sql']=pred[route][i]
            groups[r['did']].append(event)
            submitted.append(event)
        assert len(submitted)==len(rows)
        db=np.array([g[0]['db'] for g in groups.values()])
        out={}
        base=np.array([truth([r['base'] for r in g]) for g in groups.values()])
        for a in counts:
            arr=np.array([truth([r[a] for r in g]) for g in groups.values()])
            d=arr[:,5]-base[:,5]
            out[a]=dict(compare(arr,base,db),counts=dict(counts[a],dialogue_wins=int((d>0).sum()),dialogue_losses=int((d<0).sum())))
            print(ds,a,np.round(out[a]['score'],2),out[a]['counts'],flush=True)
        result[ds]=out
        (OUT/f'paired_{ds}.json').write_text(json.dumps(submitted))
    (OUT/'report.json').write_text(json.dumps(result,indent=2))
