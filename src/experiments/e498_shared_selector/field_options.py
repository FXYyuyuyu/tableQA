"""Within a matched row scaffold, collect competing specific projection declarations."""
from build import *
sys.path.insert(0,str(next(X.glob("e492_*"))))
from priors import projection

def run(ds,split):
    rows=read(HERE/f'features_{split}_{ds}.json')
    _,base,pool,meta=sources(ds,split); tr=traces(ds,split);out=[]
    for row,b,p,m in zip(rows,base,pool,meta):
        db=row['db'];q=m['q'].rsplit('|',1)[-1]
        slots=p['sqls'];bi=row['bi']; options=[];votes=[]
        bproj=parse(ds,db,b['sql'])
        for j,c in enumerate(row['g']):
            typ=projection(b['sql'] if c['base'] else slots[c['slots'][0]])
            want=('count' if re.search(r'\bhow many|\bnumber of\b',q,re.I) else
                  'distinct' if re.search(r'\bunique|\bdistinct\b',q,re.I) else
                  'all' if re.search(r'\ball (?:fields|columns|details)\b',q,re.I) else None)
            votes.append([typ==want, bool(want)])
        if row['tid'] and bproj and bi in (0,1) and len(row['g'])>=2:
            alt=row['g'][1-bi]['slots'];before=set(bproj[1])
            decl=[bindings(s,ds,db) for s in tr[str(row['did']),row['tid']]]
            for k in alt:
                proj=parse(ds,db,slots[k])
                if not proj or proj[0]!=bproj[0]:continue
                after=set(proj[1]);diff=before^after
                if not diff:continue
                # For deletion, require all retained fields named and no removed field named.
                if not all(named(f,q) for f in (after-before or after)) or any(named(f,q) for f in before-after):continue
                donors=[j for j,d in enumerate(decl) if j not in alt and d==after]
                if donors:options.append([k,donors])
        out.append(dict(options=options,projection=votes))
    (HERE/f'fields_{split}_{ds}.json').write_text(json.dumps(out))
if __name__=='__main__':run(*sys.argv[1:])
