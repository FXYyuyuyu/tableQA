"""Two private interpretations, an independent edit trajectory, and a conditional P7."""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import sqlglot
from sqlglot import exp

HERE=Path(__file__).resolve().parent
ds=sys.argv[1]
sys.path.insert(0,str(HERE.parent/'e525_compact_gap'))
import transfer525 as trial
gen=trial.gen
folder=HERE/ds
folder.mkdir(exist_ok=True)
trial.DS=ds
trial.HERE=folder

def structure(sql):
    try:
        tree=sqlglot.parse_one(sql,read='sqlite')
        # Ignore surface renaming and literal spelling when testing for duplicate plans.
        return tuple(n.key for n in tree.walk() if not isinstance(n,(exp.Identifier,exp.TableAlias,exp.Alias)))
    except (sqlglot.errors.SqlglotError, AttributeError):
        return None

def gates(dialog,checks):
    first=None
    for tid,turn in enumerate(dialog['turns'][1:],1):
        sql=gen.sqls(gen.chains(turn))
        a,b,e=[gen.execute(ds,dialog['db'],sql[k]) for k in (0,5,2)]
        if a[0]!= 'ok' or b[0]!='ok' or a[1]==b[1]:
            continue
        raw=[0,5]
        join=0 if e[0]=='ok' and e[1]==a[1] else 5 if e[0]=='ok' and e[1]==b[1] else None
        verified=False
        if join is not None:
            keys=[structure(sql[k]) for k in (2,join)]
            verified=all(keys) and keys[0]!=keys[1]
        checks.append(dict(did=dialog['did'],tid=tid,joined=join,distinct=verified))
        if first is None and verified:
            first=dict(first=tid,donors=[sql[k] for k in raw],panel='all')
    return first

def plan():
    dialogs={d['did']:d for d in gen.snapshots(ds)}
    checks=[]
    selected={did:r for did,d in dialogs.items() if (r:=gates(d,checks))}
    gen.write(folder/'gate_rows.json',checks)
    gen.write(folder/'transfer_plan.json',dict(selected=selected))
    print(ds,'all eligible',len(selected),flush=True)
    return dialogs,selected

trial.plan=plan
if __name__=='__main__':
    trial.run()
