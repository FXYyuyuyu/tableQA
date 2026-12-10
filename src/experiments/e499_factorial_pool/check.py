from run import *
import subprocess
for split in ('train','dev'):
    keys=[];labels={}
    for ds in ('sparc','cosql'):
        _,base,pool,meta=sources(ds,split)
        panels=[read(H/f'panel_{split}_{ds}.json')]
        if split=='dev':panels.append(read(H/f'panel_natural_{ds}.json'))
        for panel in panels:
            for r in panel['rows']:
                i=r['i'];b=base[i];k=(split,ds,b['db'],b['sql'],meta[i]['gold'])
                keys.append(k);labels[k]=b['after']['ts']
    p=H/f'audit_{split}.json';p.write_text(json.dumps(sorted(set(keys))))
    subprocess.run([sys.executable,str(next(X.glob('e495*/labels.py'))),str(p)],check=True)
    graded={tuple(k):v for k,v in read(p.with_suffix('.labels'))}
    print(split,len(keys),len(graded),sum(v!=graded[k] for k,v in labels.items()),flush=True)
