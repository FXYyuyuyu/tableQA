import json,statistics
from pathlib import Path
H=Path(__file__).resolve().parent
for ds in ['sparc','cosql']:
    p=json.loads((H/f'plan_dev_{ds}.json').read_text())
    expected=0
    for g in ['gap','strong']:
        active=[]
        for did,m in p.items():
            t=next((int(t) for t,v in m['sites'].items() if (v['size'][0]>v['size'][1] if g=='gap' else v['size'][1]>=2)),None)
            if t is not None:active.append((did,t,m['turns']-t))
        print(ds,g,len(active),sum(z for _,_,z in active))
        if g=='gap':prev=active
        expected=sum(z for _,_,z in set(prev+active))*4
    records=[json.loads(x.read_text()) for x in (H/'requests'/ds).glob('*.json')]
    print('done',len(list((H/'dev'/ds).glob('*.json'))),len(p),'requests',len(records),'max',expected,'mean tokens',round(sum(x['usage']['completion_tokens'] for x in records)/max(len(records),1)))
