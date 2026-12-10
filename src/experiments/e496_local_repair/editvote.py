"""Matched peer evidence on requested edits versus current component agreement."""
from repair import *
from collections import Counter
@lru_cache(24000)
def parts(ds,db,sql):
    sh=shape(ds,db,sql)
    if not sh:return
    n=sh[0];tables={t.alias_or_name.lower():t.name.lower() for t in n.find_all(exp.Table)}
    def as_text(node):
        def norm(x):
            if isinstance(x,exp.Column) and x.table.lower() in tables:
                return exp.column(x.name.lower(),table=tables[x.table.lower()])
            return x
        return node.transform(norm).sql(dialect='sqlite',normalize=True)
    return (tuple(as_text(x.unalias()) for x in n.expressions),tuple(sorted(as_text(x) for x in sh[2])),
            tuple(as_text(x) for x in (n.args['group'].expressions if n.args.get('group') else [])),
            tuple(as_text(x) for x in (n.args['order'].expressions if n.args.get('order') else [])),
            (as_text(n.args['limit']),) if n.args.get('limit') else (),
            ('distinct',) if n.args.get('distinct') else (),tuple(sorted(tables.values())))
def delta(old,new):
    if new==old:return ('keep',)
    return ('edit',tuple(sorted((Counter(new)-Counter(old)).elements())),tuple(sorted((Counter(old)-Counter(new)).elements())))
def run_edit(ds,split):
    _,base,pool,meta=sources(ds,split);out=[];events=[];stats=Counter()
    for i,(r,p) in enumerate(zip(base,pool)):
        vals={a:r['after']['ts'] for a in ('current','edit','third','current_unstratified','edit_unstratified')}
        dsdb=r['db'];sql=p['sqls'];g=groups(ds,dsdb,sql)
        if r['tid'] and len(g)>=2 and len(g[0])-len(g[1])<=1:
            sig=signature(ds,dsdb,r['sql'])
            ix=next((j for j,slots in enumerate(g[:2]) if signature(ds,dsdb,sql[slots[0]])==sig),None)
            if ix is not None:
                own=next((k for k in g[ix] if sql[k]==r['sql']),g[ix][0])
                other=g[1-ix][0];prev=pool[i-1]['sqls']
                first,alt,anchor=[parts(ds,dsdb,s) for s in (r['sql'],sql[other],base[i-1]['sql'])]
                if first and alt and anchor:
                    stats['comparable']+=1
                    histories=[signature(ds,dsdb,s) if s else None for s in prev]
                    donors=[(k,parts(ds,dsdb,prev[k]),parts(ds,dsdb,s)) for k,s in enumerate(sql) if k not in (own,other)]
                    signals={};picks={}
                    for arm in vals:
                        yes=no=0
                        for j,(a,b,h) in enumerate(zip(first,alt,anchor)):
                            if a==b:continue
                            aa,bb=(a,b) if arm.startswith('current') else (delta(h,a),delta(h,b))
                            votes=defaultdict(set);counts=Counter()
                            for k,previous,current in donors:
                                if not previous or not current or histories[k] is None:continue
                                if arm=='third' and current in (first,alt):continue
                                v=current[j] if arm.startswith('current') else delta(previous[j],current[j])
                                votes[v].add(histories[k]);counts[v]+=1
                            if not counts:continue
                            win,n=counts.most_common(1)[0]
                            if n*2<=sum(counts.values()) or n<2 or (not arm.endswith('_unstratified') and len(votes[win])<2):continue
                            yes+=int(win==bb);no+=int(win==aa)
                        if yes or no:signals[arm]=[yes,no]
                        if yes and not no:
                            picks[arm]=other;vals[arm]=p['flags'][other]
                    if signals:events.append(dict(i=i,did=r['did'],tid=r['tid'],db=dsdb,q=meta[i]['q'],base=r['after']['ts'],signals=signals,picks=picks,labels=vals.copy()))
        out.append(dict(did=r['did'],base=r['after']['ts'],**vals))
    scores={a:paired(out,'base',a) for a in vals}
    scores['edit_vs_current']=paired(out,'current','edit')
    scores['history_strata_increment']=paired(out,'current_unstratified','current')
    write(H/f'edit_{split}_{ds}.json',dict(n=len(out),stats=stats,scores=scores,events=events))
if __name__=='__main__':
    # The dev SQL archive stores the seven predictions; TS flags come from the matching formal view.
    original=sources
    def sources(ds,split):
        data=original(ds,split)
        if split=='dev':
            graded=read(next(X.glob('e492*/dev/paired_'+ds+'.json')))
            assert len(graded)==len(data[2])
            for row,ref in zip(data[2],graded):
                assert (row['did'],row['tid'])==(ref['did'],ref['tid'])
                row['flags']=ref['arms']['typed_select']['slots']
        return data
    run_edit(*sys.argv[1:3])
