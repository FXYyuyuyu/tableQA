"""Let a distinct nonempty P3 minority supply the second explanation as well."""
import json
from pathlib import Path
import sys
from run import gen,structure,trial,ds,HERE

original=HERE/ds
folder=original/'symmetric'
folder.mkdir(exist_ok=True)
trial.HERE=folder
def plan():
    dialogs={d['did']:d for d in gen.snapshots(ds)}
    old=gen.read(original/'transfer_plan.json')['selected']
    selected={};changed={}
    for did,d in dialogs.items():
        for i,t in enumerate(d['turns'][1:],1):
            if did in old and old[did]['first']==i:
                selected[did]=dict(old[did],kind='P3_support')
                break
            sql=gen.sqls(gen.chains(t))
            a,b,e=[gen.execute(ds,d['db'],sql[k]) for k in (0,5,2)]
            if not (a[0]==b[0]==e[0]=='ok' and a[1]==b[1] and a[1]!=e[1]):
                continue
            shape=[structure(sql[k]) for k in (0,5)]
            if all(shape) and shape[0]!=shape[1]:
                selected[did]=dict(first=i,donors=[sql[0],sql[2]],panel='all',kind='P3_minority')
                changed[did]=selected[did]
                break
    gen.write(folder/'transfer_plan.json',dict(selected=selected))
    print(ds,'symmetric',len(selected),'new branching',len(changed),flush=True)
    return dialogs,changed
trial.plan=plan
if __name__=='__main__':
    trial.run()
