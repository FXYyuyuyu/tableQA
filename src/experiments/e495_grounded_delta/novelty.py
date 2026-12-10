"""Contrastive intervention: require an observable omission in the incumbent as well."""
from probe import *
from lineage import bridges,donor_filters
@lru_cache(8000)
def missing(ds,db,sql,f):
    sh=shape(ds,db,sql)
    if not sh:return False
    n=sh[0];aliases=[t.alias_or_name for t in n.find_all(exp.Table) if t.name.lower()==f[0]]
    if len(aliases)!=1 or f in sh[3]:return False
    condition=exp.EQ(this=exp.column(f[1],table=aliases[0],quoted=True),expression=exp.Literal.string(f[2]))
    probe=n.where(condition).sql(dialect='sqlite');before=signature(ds,db,sql);after=signature(ds,db,probe)
    return before is not None and after is not None and before!=after
def annotated(ds,db,sql):
    # SQLite accepts double-quoted strings when the token is not a visible column.
    try:tree=sqlglot.parse_one(sql,read='sqlite')
    except Exception:return set()
    result=set()
    for n in tree.find_all(exp.Select):
        owners={t.alias_or_name.lower():t.name.lower() for t in n.find_all(exp.Table) if t.find_ancestor(exp.Select) is n}
        def fields(col):
            if not isinstance(col,exp.Column):return []
            return [(t,col.name.lower()) for a,t in owners.items() if (not col.table or col.table.lower()==a) and col.name.lower() in schema(ds,db).get(t,())]
        for eq in n.find_all(exp.EQ):
            if eq.find_ancestor(exp.Select) is not n:continue
            for col,lit in [(eq.this,eq.expression),(eq.expression,eq.this)]:
                if len(fields(col))!=1:continue
                if isinstance(lit,exp.Literal):val=lit.this if lit.is_string else float(lit.this)
                elif isinstance(lit,exp.Column) and not lit.table and lit.this.args.get('quoted') and not fields(lit):val=lit.name
                else:continue
                result.add((*fields(col)[0],val))
    return result
def run_novel(ds,split):
    events={e['i']:e for e in read(H/f'{split}_{ds}.json')['events']}
    meta_rows=read(next(X.glob('e383*/pool_'+ds+'_scoped_values.json'))) if split=='train' else []
    stats=defaultdict(Counter);out=[];changes=[]
    for i,(r,_) in enumerate(inputs(ds) if split=='train' else dev_rows(ds)):
        db=r['db'];base=r['selected'];labels={m:r['base'] for m in ('question','cross','admit_unique')}
        if i in events:
            e=events[i];cards=e['cards'];sql=r['sqls'];gs=groups(ds,db,sql);bs=signature(ds,db,base)
            gold=meta_rows[i]['gold'] if split=='train' else r['gold'];gold_filters=annotated(ds,db,gold)
            original=donor_filters(ds,db,base)
            proposed={a:set() for a in labels}
            for c in cards:
                f=tuple(c['f']);good=[k for k in c['voters'] if material(ds,db,sql[k],f)]
                if not good:continue
                tags=['material']
                if c['unique']:tags.append('unambiguous')
                else:tags.append('ambiguous')
                absent=missing(ds,db,base,f)
                if absent:tags.append('observable_omission')
                for tag in tags:
                    cnt=stats[tag];cnt['facts']+=1
                    cnt['direct_gold']+=int(f in gold_filters)
                    cnt['gold_direct_or_fk']+=int(f in gold_filters or bool(bridges(ds,db,f)&gold_filters))
                if not absent:continue
                for g in gs:
                    if signature(ds,db,sql[g[0]])==bs:continue
                    recv=set(g)&set(good)
                    if not recv:continue
                    if c['unique']:proposed['question'].update(recv)
                    if c['unique'] or set(good)-set(g):proposed['cross'].update(recv)
                    # Preserve unresolved bindings supported by other current slots.
                    competitors=[x for x in cards if x['phrase']==c['phrase'] and x['f']!=c['f'] and x['voters']]
                    if not competitors and (c['unique'] or set(good)-set(g)):proposed['admit_unique'].update(recv)
            for arm,slots in proposed.items():
                if slots and len({signature(ds,db,sql[k]) for k in slots})==1:
                    k=min(slots);labels[arm]=r['correct'][k]
                    changes.append(dict(i=i,did=r['did'],tid=r['tid'],arm=arm,base=r['base'],ts=labels[arm]))
        out.append(dict(did=r['did'],base=r['base'],**labels))
    write(H/f'novelty_{split}_{ds}.json',dict(stats=stats,events=changes,scores={a:paired(out,'base',a) for a in labels}))
if __name__=='__main__':run_novel(*sys.argv[1:3])
