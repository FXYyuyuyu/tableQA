"""Primary-key tests for implicit identity and donor-proposed foreign-key literals."""
from probe import *
from priors import entity
@lru_cache(None)
def links(ds,db):
    m=next(x for x in read(ROOT/'data'/ds/'tables.json') if x['db_id']==db)
    fields=[(m['table_names_original'][i].lower(),c.lower()) if i>=0 else None for i,c in m['column_names_original']]
    return [(fields[a],fields[b]) for a,b in m['foreign_keys']]
@lru_cache(None)
def primary(ds,db,t):
    with sqlite3.connect(dbpath(ds,db).resolve().as_uri()+'?mode=ro',uri=True) as conn:
        return [r[1].lower() for r in sorted(conn.execute('PRAGMA table_info('+quote(t)+')'),key=lambda r:r[5]) if r[5]]
def identities(ds,db,sqls,f):
    records=[entity(ds,db,s) for s in sqls]
    if not all(records) or records[0][0]!=records[1][0] or any(r[3] for r in records):return
    table=records[0][0];pk=primary(ds,db,table)
    if len(pk)!=1:return
    t,col,v=f
    with sqlite3.connect(dbpath(ds,db).resolve().as_uri()+'?mode=ro',uri=True) as conn:
        conn.set_progress_handler(lambda:time.monotonic()>deadline,3000);deadline=time.monotonic()+2
        if t==table:
            query=f'SELECT {quote(pk[0])} FROM {quote(t)} WHERE {quote(col)}=?'
        else:
            paths=[(left,right) for a,b in links(ds,db) for left,right in ((a,b),(b,a)) if left[0]==table and right[0]==t and unique(ds,db,right)]
            if len(paths)!=1:return
            left,right=paths[0]
            query=f'SELECT x.{quote(pk[0])} FROM {quote(table)} x JOIN {quote(t)} y ON x.{quote(left[1])}=y.{quote(right[1])} WHERE y.{quote(col)}=?'
        try:members=conn.execute(query,(v,)).fetchmany(30001)
        except sqlite3.Error:return
        if len(members)>30000:return
    a,b=[r[1]&set(members) for r in records]
    return dict(before=[len(r[1]) for r in records],after=[len(a),len(b)],different=a!=b,only_one=bool(a)!=bool(b))
@lru_cache(4096)
def bridges(ds,db,f):
    t,col,v=f;out=set()
    for a,b in links(ds,db):
        for child,parent in ((a,b),(b,a)):
            if parent[0]!=t or child[0]==t or not unique(ds,db,parent):continue
            vals=matchkeys(ds,db,f,parent[1])
            if not vals or len(vals)!=1:continue
            import ast
            val=ast.literal_eval(next(iter(vals)))
            if isinstance(val,(str,int,float)):out.add((*child,val))
    return out
def donor_filters(ds,db,sql):
    sh=shape(ds,db,sql)
    if not sh:return {}
    n,_,clauses,_=sh
    aliases={t.alias_or_name.lower():t.name.lower() for t in n.find_all(exp.Table)}
    out={}
    for i,v in enumerate(clauses):
        if not isinstance(v,exp.EQ):continue
        for col,lit in ((v.this,v.expression),(v.expression,v.this)):
            if not isinstance(col,exp.Column) or not isinstance(lit,exp.Literal):continue
            owners=[t for a,t in aliases.items() if (not col.table or col.table.lower()==a) and col.name.lower() in schema(ds,db).get(t,())]
            if len(owners)!=1:continue
            try:val=lit.this if lit.is_string else float(lit.this)
            except ValueError:continue
            out[owners[0],col.name.lower(),val]=i
    return out
def audit(ds,split):
    pool={x['i']:x for x in read(H/f'{split}_{ds}.json')['events']}
    stats=Counter();events=[];out=[];prev=None
    for i,(r,_) in enumerate(inputs(ds) if split=='train' else dev_rows(ds)):
        db=r['db'];sql=r['sqls'];groups_now=groups(ds,db,sql);base=r['base'];selected=r['selected'];changed=base
        if not r['tid']:prev=None
        if i in pool and prev and len(prev)==2:
            current=pool[i];obs=set();direction=set();cand=set();notes=[]
            pred=[donor_filters(ds,db,s) for s in sql]
            for c in current['cards']:
                f=tuple(c['f']);anchor=[p[0] for p in prev]
                tests=c['prior'][:]
                hidden=identities(ds,db,anchor,f)
                if hidden:tests.append(hidden)
                if tests:obs.add('checked')
                for v in tests:
                    if v['different']:obs.add('different')
                    if v['only_one']:
                        obs.add('only_one');direction.add(int(v['after'][0]==0))
                paths=bridges(ds,db,f)
                if paths:obs.add('lookup_path')
                for k,binds in enumerate(pred):
                    for key in paths & binds.keys():
                        obs.add('path_in_candidate')
                        if key in donor_filters(ds,db,selected):continue
                        own=next((g for g in groups_now if k in g),[])
                        donors=[j for j,p in enumerate(pred) if j not in own and key in p]
                        if not donors or not own:continue
                        n,_,clauses,_=shape(ds,db,sql[k])
                        rest=[c.copy() for j,c in enumerate(clauses) if j!=binds[key]]
                        n=n.copy();n.set('where',exp.Where(this=exp.and_(*rest)) if rest else None)
                        test=signature(ds,db,n.sql(dialect='sqlite'))
                        if test is None or test==signature(ds,db,sql[k]):continue
                        cand.add(k);obs.add('external_bridge')
                if tests and any(v['different'] for v in tests):notes.append(dict(f=f,tests=tests))
            if len(direction)==1:
                j=next(iter(direction));obs.add('preferred_valid' if prev[j][1] else 'preferred_wrong')
                if prev[0][1]!=prev[1][1]:obs.add('discriminates_ts_correct' if prev[j][1] else 'discriminates_ts_wrong')
            if cand and len({signature(ds,db,sql[k]) for k in cand})==1:
                changed=r['correct'][min(cand)];obs.add('reroute')
            stats.update(obs)
            if notes or cand:events.append(dict(i=i,did=r['did'],tid=r['tid'],q=r['q'],prev=prev,conditions=notes,flags=sorted(obs),choices=sorted(cand)))
        prev=[(sql[g[0]],r['correct'][g[0]]) for g in groups_now[:2]]
        out.append(dict(did=r['did'],base=base,bridge=changed))
    write(H/f'lineage_{split}_{ds}.json',dict(stats=stats,scores=paired(out,'base','bridge'),events=events))
if __name__=='__main__':audit(*sys.argv[1:3])
