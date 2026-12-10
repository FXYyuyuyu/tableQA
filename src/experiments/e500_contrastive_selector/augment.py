"""Create minimum-edit, execution-certified training pairs from gold and actual chain clauses."""
import hashlib,sys,json
from pathlib import Path
H=Path(__file__).resolve().parent;sys.path.insert(0,str(next(H.parent.glob('e498_*'))))
from build import exp,sqlglot,sources,signature,parts,perturbed
sys.path.insert(0,str(H))
from diff import differences
def h(s):return hashlib.sha256(s.encode()).hexdigest()
def pack(ds,db,sql,prior):
    from build_pairs import preview
    a=parts(ds,db,sql);b=parts(ds,db,prior);change=''
    if a and b:change=' changed: '+', '.join(n for n,x,y in zip(['output','filters','group','order','limit','distinct','tables'],a,b) if x!=y)
    return 'votes 2'+change+'; original '+preview(signature(ds,db,sql))+'; reduced '+preview(perturbed(ds,db,sql))
def node(s):
    try:return sqlglot.parse_one(s,read='sqlite')
    except Exception:return None
def main():
    out=[];seen=set()
    for ds in ('sparc','cosql'):
        _,base,pool,meta=sources(ds,'train');count=0
        for i,(b,p,m) in enumerate(zip(base,pool,meta)):
            if not b['tid']:continue
            db=b['db'];gold=node(m['gold'])
            if not isinstance(gold,exp.Select):continue
            correct=gold.sql(dialect='sqlite',normalize=True)
            oracle=signature(ds,db,correct)
            if oracle is None:continue
            edits=[]
            for donor in set(p['sqls']+[base[i-1]['sql']]):
                n=node(donor)
                if not isinstance(n,exp.Select):continue
                for key in ['expressions','where','distinct','group','having','order','limit']:
                    a1,a2=gold.args.get(key),n.args.get(key)
                    if a1==a2:continue
                    child=gold.copy()
                    child.set(key,[v.copy() for v in a2] if isinstance(a2,list) else a2.copy() if a2 is not None else None)
                    edits.append((key,child.sql(dialect='sqlite',normalize=True)))
            for key,wrong in sorted(set(edits),key=lambda z:h(str((ds,i,z)))):
                if (db,correct,wrong,m['q']) in seen:continue
                v=signature(ds,db,wrong)
                if v is None:continue
                if v==oracle:
                    ga,wa=perturbed(ds,db,correct),perturbed(ds,db,wrong)
                    if ga is None or wa is None or ga==wa:continue
                seen.add((db,correct,wrong,m['q']))
                da,dbb=differences(correct,wrong)
                ea,eb=[pack(ds,db,s,base[i-1]['sql']) for s in (correct,wrong)]
                question=m['q'][:260]+' Earlier question: '+meta[i-1]['q'][:180]
                same=int(ea.partition('; original ')[2]==eb.partition('; original ')[2])
                texts=[]
                for own,other,ev in [(da,dbb,ea),(dbb,da,eb)]:
                    texts.append([question,'THIS '+own[:210]+' . OTHER '+other[:150]+' . '+ev+' . result comparison '+('same' if same else 'different')+' . Previous SQL '+base[i-1]['sql'][:150]])
                out.append(dict(ds=ds,db=db,i=i,clause=key,texts=texts));count+=1;break
    (H/'aug.json').write_text(json.dumps(out))
if __name__=='__main__':main()
