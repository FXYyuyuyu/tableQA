"""Generate a child-record projection from one schema-declared key join."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import hashlib
from pathlib import Path
import sqlite3
import sys
import time

from sqlglot import exp

HERE = Path(__file__).resolve().parent
EXPS = HERE.parent
sys.path.insert(0,str(EXPS/'e434_field_roles'))
from field_roles import di, model_request

SYSTEM = """Determine the population requested by the last database question. The record table already stores an identifier referring to a parent table. All requested output fields are recorded on the record table. Decide whether the user asks for the identifiers as recorded on those records even if a parent record is unavailable, explicitly restricts to records with a matching parent entity, or leaves the distinction unclear. Consider the preceding questions and which records they referred to. Return only a JSON string: "recorded_keys", "matched_parent", or "unclear". Use unclear if the wording does not settle which population is meant."""


def foreign_keys(db):
    tables = db['table_names_original']
    cols = db['column_names_original']
    pks = db['primary_keys']
    pk_counts = Counter(cols[i][0] for i in pks)
    return {(tables[cols[f][0]].casefold(),cols[f][1].casefold(),
             tables[cols[p][0]].casefold(),cols[p][1].casefold())
            for f,p in db['foreign_keys'] if p in pks and pk_counts[cols[p][0]]==1}


def variant(sql,schema,edges,allow_child_key=False):
    q = di.parse(sql)
    if not isinstance(q,exp.Select) or not q.args.get('from_') or len(list(q.find_all(exp.Select)))!=1:
        return None
    if any(q.args.get(arg) for arg in ('group','having','with_','qualify','windows')):
        return None
    if not all(isinstance(p,exp.Column) and not p.is_star for p in q.expressions):
        return None
    joins = q.args.get('joins') or []
    if len(joins)!=1 or joins[0].side or joins[0].kind not in ('','INNER') or joins[0].method:
        return None
    eq = joins[0].args.get('on')
    if not isinstance(eq,exp.EQ) or not all(isinstance(c,exp.Column) for c in (eq.left,eq.right)):
        return None
    left,right = q.args['from_'].this,joins[0].this
    if not all(isinstance(t,exp.Table) and t.name.casefold() in schema for t in (left,right)):
        return None
    if left.name.casefold()==right.name.casefold() or left.alias_or_name.casefold()==right.alias_or_name.casefold():
        return None
    def resolve(col):
        matches = [t for t in (left,right) if (not col.table or t.alias_or_name.casefold()==col.table.casefold())
                   and col.name.casefold() in {n.casefold() for n in schema[t.name.casefold()]}]
        return matches[0] if len(matches)==1 else None
    on_left,on_right = resolve(eq.left),resolve(eq.right)
    if on_left is None or on_right is None or on_left is on_right:
        return None
    proposals=[]
    for child,fk,parent,pk in [(on_left,eq.left,on_right,eq.right),(on_right,eq.right,on_left,eq.left)]:
        key = child.name.casefold(),fk.name.casefold(),parent.name.casefold(),pk.name.casefold()
        if key not in edges:
            continue
        fields = [(resolve(c),c) for c in q.expressions]
        parent_outputs=sum(t is parent for t,_ in fields)
        key_from_child=any(t is child and c.name.casefold()==fk.name.casefold() for t,c in fields)
        if not any(t is child and c.name.casefold()!=fk.name.casefold() for t,c in fields):
            continue
        if parent_outputs!=1 and not (allow_child_key and parent_outputs==0 and key_from_child):
            continue
        if any(t is None or (t is parent and c.name.casefold()!=pk.name.casefold()) for t,c in fields):
            continue
        order=q.args.get('order')
        if order and not all(isinstance(o.this,exp.Column) for o in order.expressions):
            continue
        if any(resolve(c) is not child for node in (q.args.get('where'),order) if node for c in node.find_all(exp.Column)):
            continue
        derived=q.copy()
        derived.set('from_',exp.From(this=child.copy()))
        derived.set('joins',[])
        projection = [fk.copy() if t is parent else c.copy() for t,c in fields]
        for c in projection:
            c.set('table',exp.to_identifier(child.alias_or_name,quoted=True))
        proposal=derived.select(*projection,append=False).sql(dialect='sqlite')
        proposals.append(dict(sql=proposal,ordered=bool(order),record_table=child.name,record_key=fk.name,
                              parent_table=parent.name,parent_key=pk.name,outputs=[c.name for c in projection]))
    return proposals[0] if len(proposals)==1 else None


def same_observed(database,sql,proposed,ordered):
    def result(conn,query):
        deadline=time.monotonic()+5
        conn.set_progress_handler(lambda:int(time.monotonic()>deadline),5000)
        cursor=conn.execute(query)
        rows=cursor.fetchmany(20001)
        if not rows or len(rows)>20000:
            return None
        typed=[tuple((type(value),value) for value in row) for row in rows]
        return len(cursor.description),typed if ordered else Counter(typed)
    try:
        with closing(sqlite3.connect(database.resolve().as_uri()+'?mode=ro',uri=True)) as conn:
            conn.execute('BEGIN')
            base=result(conn,sql)
            return base is not None and base==result(conn,proposed)
    except (sqlite3.Error,UnicodeError):
        return False


def decide(job):
    ds,questions,sql,prop,db=job
    path=di.ROOT/'data'/ds/'database'/db/(db+'.sqlite')
    if not same_observed(path,sql,prop['sql'],prop['ordered']):
        return None,'observation'
    content={k:v for k,v in prop.items() if k not in ('sql','ordered')}
    content.update(prior_questions=questions[:-1],current_question=questions[-1],original_query=sql)
    port=8017+int(hashlib.sha256(repr(questions).encode()).hexdigest(),16)%2
    req,decision=model_request(HERE/'answers',port,SYSTEM,content,435)
    return req,decision if decision in ('recorded_keys','matched_parent','unclear') else 'invalid'


def possible_edges(meta):
    declared=foreign_keys(meta)
    pks=meta['primary_keys']
    cols=meta['column_names_original']
    tables=meta['table_names_original']
    types=meta['column_types']
    counts=Counter(cols[p][0] for p in pks)
    inferred=set()
    for p in pks:
        parent,name=cols[p]
        if counts[parent]!=1 or name.casefold() in ('id','key','code'):
            continue
        for f,(child,other) in enumerate(cols):
            if child<0 or child==parent or f in pks or name.casefold()!=other.casefold() or types[f]!=types[p]:
                continue
            inferred.add((tables[child].casefold(),other.casefold(),tables[parent].casefold(),name.casefold()))
    return declared|inferred


def included(database,prop):
    def quote(s):
        return '"'+s.replace('"','""')+'"'
    child,fk,parent,pk=[quote(prop[k]) for k in ('record_table','record_key','parent_table','parent_key')]
    observed=f'SELECT {fk} FROM {child} WHERE {fk} IS NOT NULL'
    diff=f'{observed} EXCEPT SELECT {pk} FROM {parent}'
    try:
        with closing(sqlite3.connect(database.resolve().as_uri()+'?mode=ro',uri=True)) as con:
            deadline=time.monotonic()+5
            con.set_progress_handler(lambda:int(time.monotonic()>deadline),5000)
            con.execute('BEGIN')
            return bool(con.execute(f'SELECT EXISTS({observed}), NOT EXISTS({diff})').fetchone()==(1,1))
    except sqlite3.Error:
        return False


def main(expanded=False):
    (HERE/'answers').mkdir(exist_ok=True)
    for ds in ('sparc','cosql'):
        metas=di.read(di.ROOT/'data'/ds/'tables.json')
        catalog=di.catalog(ds)
        declared={d['db_id']:foreign_keys(d) for d in metas}
        edges={d['db_id']:possible_edges(d) for d in metas} if expanded else declared
        frozen=di.read(EXPS/'e422_observed_exclusion'/f'paired_train_{ds}.json')
        source=list(di.rows('train',ds))
        assert len(source)==len(frozen)
        history=defaultdict(list)
        result=[]
        jobs=[]
        for inp,row in zip(source,frozen):
            did,tid,db=row['did'],row['tid'],row['db']
            assert (did,tid,db)==(inp['did'],inp['tid'],inp['db']) and len(history[did])==tid
            history[did].append(inp['q'])
            sql=row['sql']
            record=dict(did=did,tid=tid,db=db,arms={a:dict(sql=sql,reason='ineligible') for a in ('observed','reviewed')})
            prop=variant(sql,catalog[db],edges[db],allow_child_key=expanded)
            if prop:
                key=tuple(prop[k].casefold() for k in ('record_table','record_key','parent_table','parent_key'))
                prop['evidence']='declared' if key in declared[db] else 'observed_inclusion'
                if prop['evidence']=='observed_inclusion' and not included(di.ROOT/'data'/ds/'database'/db/(db+'.sqlite'),prop):
                    prop=None
            if prop:
                jobs.append((len(result),(ds,history[did].copy(),sql,prop,db)))
            result.append(record)
        with ThreadPoolExecutor(8) as pool:
            answers=list(pool.map(decide,[j for _,j in jobs]))
        for (index,job),(req,decision) in zip(jobs,answers):
            prop=job[3]
            arms=result[index]['arms']
            for a in arms.values():
                a.update(reason=decision,request=req)
            if decision!='observation':
                arms['observed']['sql']=prop['sql']
            if decision=='recorded_keys':
                arms['reviewed']['sql']=prop['sql']
            result[index]['proposal']=prop
        prefix='expanded' if expanded else 'pred'
        di.write(HERE/f'{prefix}_train_{ds}.json',result)
        print(ds,len(result),len(jobs),flush=True)


if __name__=='__main__':
    # Importing the repository scorer resets sys.argv; configure this variant by environment.
    import os
    main(os.environ.get('KEY_EVIDENCE')=='observed')
