"""Generate row counts and orderings against an explicit, dialogue-local list state."""
from contextlib import closing
from dataclasses import dataclass
import re
import sqlite3

from sqlglot import exp
from rowset import describe,compile_plan

POLITE=r'(?:(?:okay|ok|yes|thanks|great|please|now|then|can you|could you|can we|tell me)\b[\s,.:!?]*)*'
OBJ=r'(?:them|it|these|those|(?:(?:those|these|the|this|that|my|previous|original|the previous)\s+)?(?:results?|rows?|list|ones|entries|records|items))'
SORT=re.compile(r'^'+POLITE+r'(?:(?:sort|order|arrange|rank)\s+(?:'+OBJ+r'\b|by\b)|(?:show|display|list|give)\s+(?:me\s+)?'+OBJ+r'\s+(?:again\s+)?(?:in\b|sorted by\b|ordered by\b)|(?:what|how) about (?:in )?(?:ascending|descending|alphabetic(?:al)?) order\b)',re.I)
NEW_OP=re.compile(r'\b(?:where|which have|with more|with less|only|top|first \d|last \d|limit|and (?:show|give|return|list|filter|include)|as well as|along with)\b',re.I)
COUNT=re.compile(r'^'+POLITE+r'(?:how many\s+(?:(?:of )?(?:them|these|those)(?: are there)?|are there|(?:[a-z]+\s+){0,4}(?:are (?:there )?)?(?:in|on|from) (?:that|this|the|the previous) (?:list|result[s ]*|table)|(?:[a-z]+\s+){0,3}are (?:listed|shown))|(?:count|give me the (?:number|count) of)\s+(?:them|these|those|the (?:rows|entries|results|records)(?: in (?:this|the) list)?))[?!. ]*$',re.I)
REUSE=re.compile(r'\b(?:again|previous (?:list|results)|original (?:list|results))\b',re.I)
REDISPLAY=re.compile(r'^'+POLITE+r'(?:show|list|display|give) (?:me )?'+OBJ+r'(?: again)?[?!. ]*$',re.I)


@dataclass(frozen=True)
class Memory:
    sql:str
    turn:int


def list_relation(sql,schema):
    rel=describe(sql,schema)
    return rel if rel and rel.kind!='count_source' else None


def binding(q,schema):
    refs=[q.args['from_'].this]+[j.this for j in q.args.get('joins',[])]
    return {t.alias_or_name.casefold():t.name.casefold() for t in refs}


def field(c,refs,schema):
    if not isinstance(c,exp.Column) or c.is_star:
        return None
    matches=[(a,t) for a,t in refs.items() if (not c.table or a==c.table.casefold())
             and c.name.casefold() in {s.casefold() for s in schema[t]}]
    if len(matches)!=1:
        return None
    _,t=matches[0]
    return t,c.name.casefold()


def predicate_keys(q,refs,schema):
    if not q.args.get('where'):
        return set()
    if len(list(q.find_all(exp.Select)))!=1:
        return None
    def parts(expr):
        if isinstance(expr,exp.And):
            yield from parts(expr.left)
            yield from parts(expr.right)
        else:
            yield expr
    keys=set()
    for p in parts(q.args['where'].this):
        p=p.copy()
        for col in list(p.find_all(exp.Column)):
            key=field(col,refs,schema)
            if not key:
                return None
            col.replace(exp.column(key[1],table=key[0]))
        keys.add(p.sql(dialect='sqlite',normalize=True))
    return keys


def sort_on_previous(old,current,schema):
    now=list_relation(current,schema)
    prior=old.query
    if not now or old.kind!='source_rows' or now.kind!='source_rows':
        return None
    q=now.query
    if any(t.args.get(k) for t in (prior,q) for k in ('limit','offset')) or not q.args.get('order'):
        return None
    oldrefs=binding(prior,schema)
    newrefs=binding(q,schema)
    if set(oldrefs.values())!=set(newrefs.values()):
        return None
    # Preserve the entire previous join graph. Additional/different joins could
    # represent a requested narrowing; only transfer compatible FROM clauses.
    def normalized_source(tree,refs):
        cp=tree.copy()
        for k in ('where','order','distinct','limit','offset'):
            cp.set(k,None)
        cp=cp.select(exp.Literal.number(1),append=False)
        for c in list(cp.find_all(exp.Column)):
            name=field(c,refs,schema)
            if not name:
                return None
            c.replace(exp.column(name[1],table=name[0]))
        for t in cp.find_all(exp.Table):
            t.set('alias',None)
        return cp.sql(dialect='sqlite',normalize=True)
    before,after=normalized_source(prior,oldrefs),normalized_source(q,newrefs)
    if not before or before!=after:
        return None
    old_filters,new_filters=predicate_keys(prior,oldrefs,schema),predicate_keys(q,newrefs,schema)
    if new_filters is None or old_filters is None or new_filters-old_filters:
        return None
    aliases={t:a for a,t in oldrefs.items()}
    order=q.args['order'].copy()
    for node in order.expressions:
        key=field(node.this,newrefs,schema)
        if not key:
            return None
        node.set('this',exp.column(key[1],table=aliases[key[0]],quoted=True))
    result=prior.copy()
    result.set('order',order)
    return result.sql(dialect='sqlite')


def update(question,raw,last,retained,turn,schema,db,persistent):
    q=question.split('|')[-1].strip()
    previous=list_relation(last,schema)
    anchor=Memory(last,turn-1) if previous else None
    if not anchor and persistent and retained and REUSE.search(q):
        anchor=retained
        previous=list_relation(anchor.sql,schema)
    sql=raw
    why='ordinary'
    if anchor and previous and COUNT.fullmatch(q):
        packet=dict(op='count',fields=[],where=None,order=[])
        proposed,_=compile_plan(previous,packet,q,db)
        if proposed:
            return proposed,'count_list',anchor if persistent else None,anchor.turn
    if anchor and previous and SORT.search(q) and not NEW_OP.search(q):
        proposal=sort_on_previous(previous,raw,schema)
        if proposal:
            sql,why=proposal,'sort_list'
    elif anchor and REUSE.search(q) and REDISPLAY.fullmatch(q):
        sql,why=anchor.sql,'repeat_list'
    if why!='ordinary':
        try:
            with closing(sqlite3.connect(db.resolve().as_uri()+'?mode=ro',uri=True)) as con:
                con.execute('EXPLAIN QUERY PLAN '+sql).fetchall()
        except sqlite3.Error:
            sql,why=raw,'ordinary'
    state=Memory(sql,turn) if list_relation(sql,schema) else None
    return sql,why,state,anchor.turn if why!='ordinary' else None
