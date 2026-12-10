"""Score regenerated receiver with TS and replay uniformly on the four-billion base."""
import sys,subprocess,sqlite3,time
from common516 import HERE,X,read,save
from messages import groups
def result(ds,db,sql):
    if not sql:return None
    con=sqlite3.connect((X.parents[1]/'data'/ds/'database'/db/(db+'.sqlite')).resolve().as_uri()+'?mode=ro',uri=True)
    try:
        end=time.monotonic()+3;con.set_progress_handler(lambda:int(time.monotonic()>end),1000);cur=con.execute(sql)
        cols=tuple(z[0].lower() for z in cur.description);rows=tuple(sorted(tuple('' if v is None else str(v) for v in rr) for rr in cur.fetchmany(20000)))
        return (rows,len(cols)) if rows else ((),cols)
    except sqlite3.Error:return None
    finally:con.close()
def evaluate(size):
    generated=read(HERE/f'generated_{size}.json');out=[]
    for ds in ('sparc','cosql'):
        inputs=read(HERE/f'fork_{ds}.json');base=read(HERE/f'pools_{ds}.json');replay=[r for r in read(HERE/f'replay_{ds}.json') if r['mode']=='q4b']
        names=('blind','private','peer');work=[(r,a) for r in inputs for a in names]
        path=HERE/f'raw_{size}_{ds}.json';save(path,[(generated[f"{ds}-{r['i']}-{a}"]['sql'],r['db']) for r,a in work])
        subprocess.run([sys.executable,str(next(X.glob('e499*/fix.py'))),str(path),ds],check=True,stdout=subprocess.DEVNULL)
        fixed=read(path.with_suffix('.fixed'))
        jpath=HERE/f'grade_{size}_{ds}.json';jobs=[('dev',ds,r['db'],s,base[r['i']]['gold']) for (r,a),s in zip(work,fixed)]
        save(jpath,sorted(set(j for j in jobs if j[3])))
        subprocess.run([sys.executable,str(next(X.glob('e498*/grade_six.py'))),str(jpath)],check=True)
        flags={tuple(j):v['ts'] for j,v in read(jpath.with_suffix('.labels'))}
        for ii,r in enumerate(inputs):
            i=r['i'];k=r['k'];db=r['db'];trace=replay[i];pool=base[i]['q4b']
            sigs=[result(ds,db,s) for s in pool];oldg=groups(sigs)
            assert oldg==trace['groups'],(ds,i)
            old=trace['flags']
            entry=dict(ds=ds,i=i,did=r['did'],ref=r['ref'],k=k,d=r['d'],baseline=dict(y=trace['base'],slot=old[k],cov=any(old)))
            for ix,a in enumerate(names,3*ii):
                sql=fixed[ix];g=sigs[:];g[k]=result(ds,db,sql);votes=groups(g);ys=old[:];ys[k]=bool(flags.get(jobs[ix]))
                entry[a]=dict(slot=ys[k],cov=any(ys),y=bool(votes and ys[votes[0][0]]),sql=sql)
            out.append(entry)
    save(HERE/f'forkscores_{size}.json',out)
if __name__=='__main__':evaluate(sys.argv[1])
