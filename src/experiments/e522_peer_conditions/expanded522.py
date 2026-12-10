"""Held-out training-mirror test of provenance-checked multi-table observations."""
from functools import lru_cache
import re
import sqlite3
import sys
import time

import sqlglot
from sqlglot import exp

import native522 as base

H=base.H/"expanded"
original_panel=base.panel
H.mkdir(exist_ok=True)
CARRY=re.compile(r"\b(these|those|they|them|their|each|same|above|previous|that|he|she|his|her|it|also|what about|how about|which one)\b",re.I)
AGG=re.compile(r"\b(count|number|many|average|mean|total|sum|minimum|maximum|per|each|most|least)\b",re.I)
RANK=re.compile(r"\b(top|first|last|most|least|highest|lowest|sort|order|youngest|oldest|largest|smallest)\b",re.I)


def panel(ds):
    return original_panel(ds,48,96)


@lru_cache(None)
def columns(ds,db):
    with base.connect(ds,db) as con:
        tables=[r[0] for r in con.execute("select name from sqlite_master where type='table'")]
        return {t.lower():{v[1].lower() for v in con.execute('pragma table_info("'+t.replace('"','""')+'")')} for t in tables}


def facts(ds,db,sql,q):
    result=[]
    try:
        tree=sqlglot.parse_one(sql,read="sqlite")
        if not isinstance(tree,exp.Select) or tree.args.get("with_"):
            return []
        tables={t.alias_or_name.lower():t.name.lower() for t in tree.find_all(exp.Table) if t.find_ancestor(exp.Select) is tree}
        if not tables or len(list(tree.find_all(exp.Select)))!=1:
            return []
        with base.connect(ds,db) as con:
            end=time.monotonic()+2
            con.set_progress_handler(lambda:int(time.monotonic()>end),1000)
            rows=con.execute(sql).fetchmany(13)
            if not rows:return []
        def origin(node):
            if not isinstance(node,exp.Column):return None
            col=node.name.lower()
            owners=[t for alias,t in tables.items() if (not node.table or alias==node.table.lower()) and col in columns(ds,db).get(t,set())]
            return dict(table=owners[0],column=col) if len(owners)==1 else None
        def add(kind,src,**kw):
            f=dict(kind=kind,**src,**kw)
            if f not in result:result.append(f)
        for i,node in enumerate(tree.expressions):
            expr=node.unalias()
            src=origin(expr)
            if src:
                add("field",src)
                if base.schema(ds,db)[1].get(src["table"])==src["column"] and len(rows)<=12 and all(isinstance(r[i],(int,float,str)) for r in rows):
                    add("entity_keys",src,values=sorted({r[i] for r in rows},key=str))
            elif isinstance(expr,exp.AggFunc):
                arg=expr.this
                if isinstance(arg,exp.Distinct) and len(arg.expressions)==1:arg=arg.expressions[0]
                src=origin(arg)
                if src:add("aggregate",src,operation=expr.key,distinct=isinstance(expr.this,exp.Distinct))
        for clause,kind in (("group","group_key"),("order","rank_key")):
            group=tree.args.get(clause)
            for node in group.expressions if group else []:
                src=origin(node.this if isinstance(node,exp.Ordered) else node)
                if src:add(kind,src,**({"direction":"desc" if node.args.get("desc") else "asc"} if kind=="rank_key" else {}))
        def conjuncts(x):
            if isinstance(x,exp.And):yield from conjuncts(x.this);yield from conjuncts(x.expression)
            else:yield x
        where=tree.args.get("where")
        if where:
            for node in conjuncts(where.this):
                if isinstance(node,exp.EQ) and isinstance(node.expression,exp.Literal) and base.mentioned(q,node.expression.this):
                    src=origin(node.this)
                    if src:add("spoken_filter",src,value=node.expression.this)
        return result
    except (sqlglot.errors.SqlglotError,sqlite3.Error,ValueError,IndexError):
        return []


def relevance(f,q):
    if base.RESET.search(q):return 0
    name=f["column"].replace("_"," ")
    kind=f["kind"]
    if kind=="spoken_filter" and base.mentioned(q,f["value"]):return 4
    if base.mentioned(q,name):return 3
    if not CARRY.search(q):return 0
    if kind in ("spoken_filter","entity_keys"):return 2
    if kind=="rank_key" and RANK.search(q):return 2
    if kind in ("group_key","aggregate") and AGG.search(q):return 2
    return 0


if __name__=="__main__":
    base.facts=facts
    base.relevance=relevance
    base.run(sys.argv[1],output=H,selected_panel=panel)
