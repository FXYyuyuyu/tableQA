"""Construct oriented contrasts with a symmetric textual representation."""
from pathlib import Path
import json,sys,collections
H=Path(__file__).resolve().parent
sys.path.insert(0,str(next(H.parent.glob('e498_*'))))
from build import sources,signature,perturbed,parts
def read(p):return json.loads(p.read_text())
def preview(x):
    if x is None:return 'unknown'
    return f'{x[0]} cols, {len(x[1])} rows '+str(x[1][:1])[:75]
def run(ds,split):
    _,base,pool,meta=sources(ds,split)
    feat=read(next(H.parent.glob('e498*/features_'+split+'_'+ds+'.json')))
    out=[]
    for i,(b,p,m,f) in enumerate(zip(base,pool,meta,feat)):
        assert (b['tid'],b['did'])==(f['tid'],f['did'])==(p['tid'],p['did'])
        if not b['tid']:history=[]
        q=m['q'];old=b['sql'];db=b['db']
        row=dict(db=db,did=b['did'],tid=b['tid'],base=b['after']['ts'],choices=[])
        if history:
            bysql={old:b['after']['ts']}
            valid={k:len(g['slots']) for g in f['g'] for k in g['slots']}
            for k,s in enumerate(p['sqls']):
                if k in valid:bysql.setdefault(s,f['flags'][k])
            if len(bysql)>1:
                prior=base[i-1]['sql'];prevparts=parts(ds,db,prior)
                # Directly observed support and result changes, computed without TS.
                for s,label in bysql.items():
                    sig=signature(ds,db,s);alt=perturbed(ds,db,s)
                    support=next((valid[k] for k,x in enumerate(p['sqls']) if k in valid and signature(ds,db,x)==sig),0)
                    cp=parts(ds,db,s)
                    change=''
                    if cp and prevparts:
                        names=['output','filters','group','order','limit','distinct','tables']
                        change=' changed: '+', '.join(n for n,x,y in zip(names,cp,prevparts) if x!=y)
                    row['choices'].append(dict(sql=s,y=bool(label),evidence='votes '+str(support)+change+'; original '+preview(sig)+'; reduced '+preview(alt)))
                row.update(q=q,prior=prior,history=history[-2:])
        out.append(row);history=history+[q]
    (H/f'{split}_{ds}.json').write_text(json.dumps(out))
if __name__=='__main__':run(*sys.argv[1:])
