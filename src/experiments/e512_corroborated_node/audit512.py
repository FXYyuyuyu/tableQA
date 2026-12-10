"""Check the pre-specified gate against cached features, without rerunning the model."""
import json
from pathlib import Path
HERE=Path(__file__).resolve().parent
def read(path):return json.loads(path.read_text())
def memberships(r):
    return {k:j for j,g in enumerate(r['g']) for k in g['slots']}
out={}
for ds in ('sparc','cosql'):
    features=read(next(HERE.parent.glob(f'e498*/features_train_{ds}.json')))
    idx={(r['did'],r['tid']):r for r in features}
    for e in ('510','511','512'):
        folder=next(HERE.parent.glob(f'e{e}_*')); ps=read(folder/f'plan_{ds}.json')
        selected=[]
        for p in (ps['panel'] if e=='510' else ps):
            did=p['did'];h,l=p['pair']
            prev=memberships(idx[did,0]);curr=memberships(idx[did,1])
            curr.pop(h,None);v=curr.get(l)
            if v is not None and sum(g==v for g in curr.values())<=3 and any(g==v and k in prev and prev[k]!=prev[l] for k,g in curr.items() if k!=l):selected.append(did)
        item=dict(active=selected)
        if e!='512':
            rs=read(folder/f'paired_{ds}.json')
            diffs=[(r['labels']['reverse']['ts'],r['labels']['control']['ts']) for r in rs if r['did'] in selected]
            item['qm']=[sum(x and not y for x,y in diffs),sum(y and not x for x,y in diffs)]
        out[e,ds]=item
        print(e,ds,len(selected),item.get('qm'))
(HERE/'gate_audit.json').write_text(json.dumps({f'{e}_{ds}':v for (e,ds),v in out.items()}))
