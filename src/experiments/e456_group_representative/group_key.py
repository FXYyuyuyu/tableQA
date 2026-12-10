"""Use agreement on the counted grouping column only inside the selected execution group."""
from collections import Counter
from functools import lru_cache
from pathlib import Path
import json
import pickle
import sys

from sqlglot import exp, parse_one, errors
from sqlglot.optimizer.scope import traverse_scope

STAGE = sys.argv[1] if len(sys.argv)>1 else 'replay'
HERE=Path(__file__).resolve().parent
EXPS=HERE.parent
sys.path.insert(0,str(EXPS/'e448_cluster_scores'))
import rank as rank

def schema_map(meta):
    ts=meta['table_names_original']
    cols={name.lower():set() for name in ts}
    names=[]
    for i,c in meta['column_names_original']:
        name=(ts[i].lower(),c.lower()) if i>=0 else ('','*')
        names.append(name)
        if i>=0:cols[name[0]].add(name[1])
    pk={names[i] for i in meta['primary_keys']}
    per=Counter(t for t,c in pk)
    links={}
    for i,j in meta['foreign_keys']:
        a,b=names[i],names[j]
        if b in pk and per[b[0]]==1 and a[0]!=b[0]:
            links.setdefault(a,set()).add(b)
    return cols,{a:next(iter(bs)) for a,bs in links.items() if len(bs)==1}

def make_signature(metadata):
    fields={m['db_id']:schema_map(m) for m in metadata}
    @lru_cache(32768)
    def signature(db,sql):
        if not sql or 'having' not in sql.lower():return None
        try:
            t=parse_one(sql,read='sqlite')
            gs=list(t.find_all(exp.Group))
            if len(gs)!=1 or len(gs[0].expressions)!=1:return None
            field=gs[0].expressions[0]
            if not isinstance(field,exp.Column):return None
            owner=gs[0].parent
            having=owner.args.get('having')
            if not having or not any(c.find_ancestor(exp.Select) is owner for c in having.find_all(exp.Count)):return None
            scope=next((s for s in traverse_scope(t) if s.expression is owner),None)
            if scope is None:return None
            cols,links=fields[db]
            sources={a.lower():s.name.lower() for a,(_,s) in scope.selected_sources.items() if isinstance(s,exp.Table)}
            if len(sources)!=len(scope.selected_sources):return None
            name=field.name.lower()
            possible=[table for a,table in sources.items() if (not field.table or field.table.lower()==a) and name in cols.get(table,set())]
            if len(possible)!=1:return None
            key=(possible[0],name)
            return links.get(key,key)
        except (errors.SqlglotError,ValueError,TypeError):
            return None
    return signature

def supporters(db,chosen,cs,execution,signature):
    target=signature(db,cs[chosen]['sql'])
    if not target:return []
    same=execution(cs[chosen]['sql'])
    if same is None:return []
    groups={}
    for c in cs:
        key=signature(db,c['sql'])
        if key and execution(c['sql'])==same:groups.setdefault(key,[]).append(c)
    counts=sorted(groups.items(),key=lambda v:-len(v[1]))
    if len(counts)<2:return []
    name,items=counts[0]
    return items if name!=target and len(items)>=4 and len(items)-len(counts[1][1])>=3 else []

def evaluate():
    cache=pickle.loads((rank.ARCH/'candidate_cache.pkl').read_bytes())
    systems=rank.E.load_frozen()
    for ds in ('sparc','cosql'):
        S=systems[ds]['S'];signature=make_signature(rank.read(HERE.parents[2]/'data'/ds/'tables.json'))
        base=rank.read(rank.ARCH/f'selected_{ds}_independent.json')
        canonical=rank.read(EXPS/'e422_observed_exclusion'/f'paired_train_{ds}.json')
        archive={g['did']:g for g in map(json.loads,(rank.ARCH/f'dialogs_{ds}.jsonl').open())}
        rows=rank.read(EXPS/'e383_baseline_interface'/f'pool_{ds}_scoped_values.json')
        for row in rows:
            db=row['db'];cs=[]
            for i,tr in enumerate(archive[row['did']]['turns'][row['tid']]['arms']['independent']['chains']):
                raw=tr['pred_sql'];p=cache[ds,raw,row['gold'],db]['value']
                for sql,res in p['executions'].items():S._E[db,sql]=res
                cs.append(dict(raw=raw,sql=p['sql'],slot=i,r4=p['r4']))
            row['cands']=cs
        out=[dict(did=r['did'],tid=r['tid'],db=r['db'],arms={}) for r in rows]
        for arm in ('base','group'):
            S.set_ctx(rows);selector=rank.V.C.Selector(S)
            for i,(row,event,ref,rawref) in enumerate(zip(rows,out,canonical,base)):
                db=row['db'];selector.index=i
                if not row['tid']:state=None
                chosen=selector.choose(row)
                original=chosen['slot']
                def execution(sql):
                    result=S.exq(sql,db) if sql else None
                    return result['sig'] if result is not None else None
                support=supporters(db,original,row['cands'],execution,signature) if arm=='group' else []
                if support:
                    chosen=S.select(dict(row,cands=support),prune=False,use_route=False)
                    selector.ledger[str(row['did'])]=rank.V.C.T.contract(chosen['sql'],db,row['q'])
                sql,state,_=rank.submit(row['q'],chosen['sql'],HERE.parents[2]/'data'/ds/'database'/db/(db+'.sqlite'),state)
                if arm=='base':assert sql==ref['sql'] and original==rawref['slot']
                event['arms'][arm]=dict(sql=sql,old_slot=original,slot=chosen['slot'],support=[c['slot'] for c in support])
        rank.write(HERE/f'groups_train_{ds}.json',out)
        if ds=='cosql':
            probe=[]
            for r in rank.read(EXPS/'e454_explicit_relation/paired_cosql.json'):
                if r['db']!='insurance_fnol' or r['tid'] not in (1,2):continue
                arm=r['arms']['compiled'];db=r['db']
                cs=[dict(slot=i,sql=s) for i,s in enumerate(arm['candidates'])]
                def ex(s):
                    x=S.exq(s,db) if s else None
                    return x['sig'] if x is not None else None
                hits=supporters(db,arm['slot'],cs,ex,signature)
                probe.append(dict(did=r['did'],tid=r['tid'],selected_correct=r['labels']['compiled']['ts'],supported_slots=[c['slot']+1 for c in hits],
                                  supported_labels=[r['flags']['compiled'][c['slot']] for c in hits]))
            rank.write(HERE/'motivation.json',probe)

def score():
    sys.path.insert(0,str(EXPS/'e434_field_roles'))
    from score_experiments import comparison,prepare,trial
    trial.SETDIRS.extend(EXPS/e/'suite_extra' for e in ('e436_display_history','e437_sort_contract','e438_rowset_generation'))
    out={}
    for ds in ('sparc','cosql'):
        rows=prepare(ds,HERE,'groups')
        events=[dict(did=r['did'],tid=r['tid'],db=r['db'],q=r['q'],labels=r['labels'],choices=r['choices']) for r in rows if r['info']['arms']['group']['support'] or r['choices']['group']!=r['choices']['base']]
        out[ds]=dict(all=comparison(rows,'group','base'),outside=comparison([r for r in rows if r['db']!='insurance_fnol'],'group','base'),events=events)
        rank.write(HERE/f'paired_{ds}.json',[dict(did=r['did'],tid=r['tid'],db=r['db'],labels=r['labels']) for r in rows])
    rank.write(HERE/'report.json',out)

if __name__=='__main__':
    if STAGE=='score':score()
    else:evaluate()
