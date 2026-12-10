"""Reconstruct the online gate with all six untouched native candidates."""
from hashlib import sha256
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'e479_constraint_sharing'
sys.path.insert(0,str(OLD))
from common479 import execute, groups, read, signature, snapshots, write


def build(ds):
    routes={x['did']:x for x in read(OLD/f'terminal_cases_{ds}.json')}
    original={r['did'] for r in read(OLD/f'six_{ds}.json')['cases']}
    panel=[]
    for d in snapshots(ds):
        did,db=d['did'],d['db']
        if did not in routes:
            continue
        route=routes[did]
        tid=route['tid']
        raw=[c['pred_sql'] for c in d['turns'][tid]['arms']['independent']['chains']]
        k=(0,6)[1-sha256(f'e479/{ds}/{did}/{tid}'.encode()).digest()[0]%2]
        ranked=groups(ds,db,raw,[i for i in range(7) if i!=k])
        if len(ranked)<2 or len(ranked[1])<2 or len(ranked[0])-len(ranked[1])>1:
            continue
        if not all(execute(ds,db,raw[g[0]])[0]=='ok' for g in ranked[:2]):
            continue
        target=signature(ds,db,raw[route['groups'][1][0]])
        allowed=ranked[:2] if len(ranked[0])==len(ranked[1]) else ranked[1:2]
        if target in [signature(ds,db,raw[g[0]]) for g in allowed]:
            panel.append(dict(did=did,tid=tid,db=db,recipient=k))
    clean={r['did'] for r in panel}
    write(HERE/f'clean_{ds}.json',panel)
    print(ds,len(clean),'extra',sorted(clean-original),'removed',sorted(original-clean),flush=True)


if __name__=='__main__':
    for ds in ('sparc','cosql'):
        build(ds)
