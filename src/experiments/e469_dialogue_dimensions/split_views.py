from ast import literal_eval
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from functools import lru_cache
from pathlib import Path
import sqlite3,time
from run import H,g,prompter,call,decode,choose
from engine import select
@lru_cache(4000)
def columns(path,sql):
    if select(sql) is None:return []
    try:
        with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)) as con:
            deadline=time.monotonic()+3
            con.set_progress_handler(lambda:int(time.monotonic()>deadline),10000)
            c=con.execute('SELECT * FROM ('+sql.strip().rstrip(';')+') LIMIT 0')
            # Keep only names, never an unevaluated expression containing previous constants.
            return [n[0] if n[0].replace('_','').replace(' ','').isalnum() else '(expression)' for n in c.description]
    except (sqlite3.Error,ValueError):return []

def step(ds,db,did,j,qs,ddl,private,shown,rotation):
    path=g.ROOT/'data'/ds/'database'/db/(db+'.sqlite')
    opts=[];keys=[];fb=[]
    for k in range(2):
        if k==0:key,ans=call('full',k,ddl,qs,private[k],shown,did)
        else:
            inventory='Only previous output labels are available: '+str(columns(path,shown))
            key,ans=call('full',k,ddl,[qs[-1]],'(reconstruct independently)',inventory,did)
        private[k],vals,b=decode(ans,False,path);keys.append(key);fb.append(b)
        opts.extend((2*k+s,q) for s,q in vals)
    return dict(chosen=choose(opts,path,rotation),requests=keys,fallback=fb,candidates=opts)
def natural(ds,d,ddl):
    db=d['db'];i=d['did'];dst=H/'split'/f'{ds}-{i}.json'
    if dst.exists():return
    shown=d['first'];private=[shown,shown];rows=[]
    for j,q in enumerate(d['qs']):
        v=step(ds,db,i,j,d['qs'][:j+1],ddl,private,shown,(int(i)+j)%4) if j else dict(chosen=shown,candidates=[(0,shown)],requests=[],fallback=[])
        shown=v['chosen'];rows.append(v)
    g.write(dst,rows)
def probe(ds,d,ddl):
    for c in d['cases']:
        f=d['first']
        v=step(ds,d['db'],d['did'],1,[d['q0'],c['q']],ddl,[f,f],f,(d['did']+1)%4)
        c['arms']['split']=dict(selected=v['chosen'],candidates=v['candidates'])
    return d
if __name__=='__main__':
    (H/'split').mkdir(exist_ok=True)
    for ds in ('cosql','sparc'):
        pp=prompter(ds)
        for mode,fun in [('panel',natural),('probe',probe)]:
            panel=g.read(H/f'{mode}_{ds}.json');ddl={d['db']:pp._pm.get_db_prompt(pp._args,d['db']) for d in panel}
            with ThreadPoolExecutor(24) as pool:result=list(pool.map(lambda d:fun(ds,d,ddl[d['db']]),panel))
            if mode=='probe':g.write(H/f'split_probe_{ds}.json',result)
