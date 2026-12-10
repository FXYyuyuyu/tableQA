import json
import pickle
from pathlib import Path
H=Path(__file__).resolve().parent
ARCH=H.parent/'e392_history_factorial'


def main():
    packets=pickle.loads((ARCH/'candidate_cache.pkl').read_bytes())
    fixes={}
    for (ds,raw,_,db),p in packets.items():
        if not p['error']:
            value=p['value']['sql']
            assert fixes.setdefault((ds,db,raw),value)==value
    # This cache contains no labels or reference SQL. Use the unmodified selector repair for misses.
    (H/'repair_inputs.pkl').write_bytes(pickle.dumps(fixes))
    for ds in ('sparc','cosql'):
        tasks=[]
        for d in map(json.loads,(ARCH/f'dialogs_{ds}.jsonl').open()):
            first={}
            for j,turn in enumerate(d['turns'][:-1]):
                for k,trace in enumerate(turn['arms']['independent']['chains']):
                    raw=trace['pred_sql']
                    if fixes[ds,d['db'],raw]!=raw:
                        first.setdefault(k,j)
            for k,j in first.items():
                tasks.append(dict(did=d['did'],db=d['db'],slot=k,start=j,last=len(d['turns'])-1))
        (H/f'exposures_{ds}.json').write_text(json.dumps(tasks))


if __name__=='__main__':
    main()
