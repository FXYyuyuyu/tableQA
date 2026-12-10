"""Independent test for spoken numeric thresholds linked to a concrete schema column."""
from probe import *
from experiment import named
from priors import entity
from lineage import primary
OPS={'at least':'>=','no less than':'>=','at most':'<=','no more than':'<=','more than':'>','greater than':'>','higher than':'>','over':'>','above':'>','less than':'<','fewer than':'<','lower than':'<','under':'<','below':'<','before':'<','after':'>'}
RE=re.compile(r'\b('+'|'.join(sorted(OPS,key=len,reverse=True))+r')\s+(-?\d+(?:,\d{3})*(?:\.\d+)?)\b',re.I)
CLS={exp.GT:'>',exp.GTE:'>=',exp.LT:'<',exp.LTE:'<='}
INV={'>':'<','<':'>','<=':'>=','>=':'<='}
@lru_cache(8000)
def nums(ds,db,sql):
    sh=shape(ds,db,sql)
    if not sh:return {}
    n,_,cs,_=sh;owners={t.alias_or_name.lower():t.name.lower() for t in n.find_all(exp.Table)}
    out={}
    for j,p in enumerate(cs):
        if type(p) not in CLS:continue
        op=CLS[type(p)]
        a,b=p.this,p.expression
        if isinstance(a,exp.Literal):a,b,op=b,a,INV[op]
        if not isinstance(a,exp.Column) or not isinstance(b,exp.Literal):continue
        try:v=float(b.this)
        except ValueError:continue
        t=[t for k,t in owners.items() if (not a.table or a.table.lower()==k) and a.name.lower() in schema(ds,db).get(t,())]
        if len(t)!=1:continue
        remaining=[x.copy() for k,x in enumerate(cs) if j!=k]
        m=n.copy();m.set('where',exp.Where(this=exp.and_(*remaining)) if remaining else None)
        old,removed=signature(ds,db,sql),signature(ds,db,m.sql(dialect='sqlite'))
        out[t[0],a.name.lower(),op,v]=old is not None and removed is not None and old!=removed
    return out
@lru_cache(None)
def sides(ds,db,f):
    table,c,op,v=f;key=primary(ds,db,table);col=quote(c)
    with sqlite3.connect(dbpath(ds,db).resolve().as_uri()+'?mode=ro',uri=True) as conn:
        deadline=time.monotonic()+2;conn.set_progress_handler(lambda:time.monotonic()>deadline,3000)
        try:
            row=conn.execute(f'SELECT min({col}),max({col}),count(*)=count(CASE WHEN typeof({col}) IN (\'integer\',\'real\') THEN 1 END) FROM {quote(table)} WHERE {col} IS NOT NULL').fetchone()
            if not row[2] or row[0] is None:return False,None
            test={'>':lambda x:x>v,'>=':lambda x:x>=v,'<':lambda x:x<v,'<=':lambda x:x<=v}[op]
            if test(row[0])==test(row[1]):return False,None
            if len(key)!=1:return True,None
            rows=conn.execute(f'SELECT {quote(key[0])} FROM {quote(table)} WHERE {col} {op} ?',(v,)).fetchmany(30001)
            return True,set(rows) if len(rows)<=30000 else None
        except sqlite3.Error:return False,None
def run_num(ds,split):
    out=[];events=[];stats=Counter()
    for r,_ in (inputs(ds) if split=='train' else dev_rows(ds)):
        q=r['q'].rsplit('|',1)[-1];db=r['db'];sql=r['sqls']
        if not r['tid']:prev=[];history=set()
        here={(OPS[m[1].lower()],float(m[2].replace(',',''))) for m in RE.finditer(q)}
        new=here-history;labels={a:r['base'] for a in ('question','cross','split')}
        gs=groups(ds,db,sql)
        if new and r['tid']:
            stats['new_comparison']+=1;cards=[];choices={a:set() for a in labels}
            seen=defaultdict(list);bs=signature(ds,db,r['selected'])
            for k,s in enumerate(sql):
                for f,changes in nums(ds,db,s).items():
                    if f[2:] in new and changes:seen[f].append(k)
            for f,voters in seen.items():
                valid,keys=sides(ds,db,f)
                if not valid:continue
                explicit=named(f[1],q)
                differs=False
                if len(prev)==2 and keys is not None:
                    a,b=[entity(ds,db,s) for s in prev]
                    if a and b and a[0]==b[0]==f[0] and not a[3] and not b[3]:differs=(a[1]&keys)!=(b[1]&keys)
                cards.append(dict(f=f,voters=voters,explicit=explicit,differs=differs))
                if f in nums(ds,db,r['selected']):continue
                for g in gs:
                    kk=set(g)&set(voters)
                    if not kk or signature(ds,db,sql[g[0]])==bs:continue
                    if explicit:choices['question'].update(kk)
                    if explicit or set(voters)-set(g):choices['cross'].update(kk)
                    if differs and set(voters)-set(g):choices['split'].update(kk)
            picks={}
            for arm,slots in choices.items():
                if slots and len({signature(ds,db,sql[k]) for k in slots})==1:
                    k=min(slots);labels[arm]=r['correct'][k];picks[arm]=k
            if cards:stats['grounded_threshold']+=1
            if any(c['differs'] for c in cards):stats['different']+=1
            events.append(dict(did=r['did'],tid=r['tid'],q=q,cards=cards,picks=picks,labels=labels,base=r['base']))
        history.update(here);prev=[sql[g[0]] for g in gs[:2]]
        out.append(dict(did=r['did'],base=r['base'],**labels))
    write(H/f'number_{split}_{ds}.json',dict(stats=stats,scores={a:paired(out,'base',a) for a in labels},events=events))
if __name__=='__main__':run_num(*sys.argv[1:3])
