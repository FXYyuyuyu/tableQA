"""Recover and grade the existing Distill-Llama-8B P1 archive on both full dev sets."""
import subprocess
import sys
from family import ARCH,BASE,HERE,json,read,setup

def build(ds):
    rows=setup(ds); raw=[]
    for r in rows:
        if not r['tid']:dialog=read(ARCH/'r1'/ds/f"{r['did']}-0.json")
        t=dialog[r['tid']]
        assert (t['dialog_id'],t['turn_id'],t['db_id'],t['model'])==(r['did'],r['tid'],r['db'],'DeepSeek-R1-Distill-Llama-8B')
        raw.append([t['pred_sql'],r['db']])
    path=HERE/f'r1_raw_{ds}.json'
    path.write_text(json.dumps(raw))
    subprocess.run([sys.executable,str(next(HERE.parent.glob('e499*/fix.py'))),str(path),ds],check=True)
    fixed=read(path.with_suffix('.fixed'));known={}
    jobs=[]
    for s,r in zip(fixed,rows):
        key=('dev',ds,r['db'],s,r['gold']);jobs.append(key)
        for old,y in [*zip(r['sql'],r['flags']),*r['donors'].values(),(r['inc'],r['y'])]:
            if old==s:known[key]=bool(y)
    new=HERE/f'r1_jobs_{ds}.json';new.write_text(json.dumps(sorted(set(j for j in jobs if j[3])-known.keys())))
    subprocess.run([sys.executable,str(BASE/'grade_six.py'),str(new)],check=True)
    known.update({tuple(k):v['ts'] for k,v in read(new.with_suffix('.labels'))})
    out=[dict(did=r['did'],tid=r['tid'],db=r['db'],sql=s,y=bool(known.get(j))) for r,s,j in zip(rows,fixed,jobs)]
    (HERE/f'r1_{ds}.json').write_text(json.dumps(out))

if __name__=='__main__':build(sys.argv[1])
