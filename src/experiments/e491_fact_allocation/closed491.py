"""Regenerate the single additional voter on its own policy's actual last submission."""
import sys
ARGS=sys.argv[1:]
import pickle
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import httpx

from generate491 import HERE,EXPS,read,write,request_arm,waves
from score491 import ARCHIVE,snapshots,chains,sqls,select_rows,frozen_system,score_job


def roll(ds):
    plans=read(HERE/f'plan_{ds}.json')
    manifest=read(HERE/f'outputs_{ds}.json')
    base=read(HERE/f'paired_{ds}.json')
    by={(r['did'],r['tid']):r for r in base}
    info=read(EXPS/'e383_baseline_interface'/f'pool_{ds}_scoped_values.json')
    cache=pickle.loads((ARCHIVE/'candidate_cache.pkl').read_bytes())
    system=frozen_system()
    ids=defaultdict(list)
    for i,r in enumerate(plans):ids[r['did']].append(i)
    traces={d['did']:[sqls(chains(t)) for t in d['turns']] for d in snapshots(ds)}
    folder=HERE/'requests'/ds
    result={}
    with httpx.Client(timeout=600,trust_env=False) as client,ThreadPoolExecutor(12) as workers:
        for arm in ('public','facts'):
            anchor={i:r['public'] for i,r in enumerate(plans) if r['gate']}
            extra={i:read(folder/manifest[f"{r['did']}/{r['tid']}"][arm])['sql'] for i,r in enumerate(plans) if r['gate']}
            chosen={(r['did'],r['tid']):r['chosen'][arm] for r in base}
            calls=[]
            for iteration in range(max(map(len,ids.values()))+1):
                stale=[i for i in anchor if anchor[i]!=chosen[plans[i]['did'],plans[i]['tid']-1]]
                if not stale:break
                def update(i):
                    r=plans[i]; s=chosen[r['did'],r['tid']-1]
                    fact={k:v for k,v in waves.packet(ds,r['db'],s).items() if k!='sql'}
                    _,_,path=request_arm(client,ds,folder,{},dict(r,public=s,facts=fact),arm)
                    return i,s,path
                for i,s,path in workers.map(update,stale):
                    anchor[i]=s
                    extra[i]=read(folder/path)['sql'];calls.append((i,path))
                inputs=[];jobs=set()
                for did in sorted({plans[i]['did'] for i in stale}):
                    for i in ids[did]:
                        m=info[i]; qs=traces[did][m['tid']].copy()
                        if i in anchor:qs.append(extra[i])
                        inputs.append((i,m,{arm:qs}))
                        jobs.update((ds,s,m['gold'],m['db']) for s in qs)
                for r in select_rows(ds,inputs,jobs,[arm],cache,{ds:{'S':system}}):
                    chosen[r['did'],r['tid']]=r['arms'][arm]['chosen']
            else:raise RuntimeError('trajectory did not converge')
            rows=[]
            for i,r in enumerate(base):
                k=(r['did'],r['tid']); s=chosen[k]
                ok=r['ts'][arm] if s==r['chosen'][arm] else score_job(('train',ds,r['db'],s,info[i]['gold']))[1]['ts']
                rows.append(dict(did=k[0],tid=k[1],chosen=s,ts=ok))
            result[arm]=dict(recomputed=calls,rows=rows)
    write(HERE/f'closed_{ds}.json',result)


if __name__=='__main__':roll(ARGS[0])
