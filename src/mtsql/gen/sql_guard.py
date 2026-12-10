"""Keep the full query or reject it. Optional, proved inner-FK ambiguity binding."""
import os
import re
import sqlite3
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import sqlglot
from sqlglot import exp


@dataclass
class SQLValidation:
    sql: str = ''
    error: str = ''
    repairs: list = field(default_factory=list)


_LEX = re.compile(r"'(?:''|[^'])*'|\"(?:\"\"|[^\"])*\"|`(?:``|[^`])*`|\[(?:\]\]|[^\]])*\]|--[^\n]*(?:\n|$)|/\*[\s\S]*?\*/|\s+|.", re.S)


def clean_sql(text):
    """Collapse external whitespace/comments only; preserve literals and identifiers."""
    output=[];space=False
    for m in _LEX.finditer(text or ''):
        token=m.group()
        if token.isspace() or token.startswith('--') or token.startswith('/*'):
            space=True;continue
        if space and output:output.append(' ')
        space=False;output.append(token)
    return ''.join(output).strip().rstrip(';').strip()


def compile_query(sql, path):
    """Return a definite SQL error, or raise on infrastructure/unknown conditions."""
    if not Path(path).is_file():raise FileNotFoundError(path)
    con=sqlite3.connect(f'file:{Path(path).resolve()}?mode=ro',uri=True,timeout=2)
    started=time.monotonic();con.set_progress_handler(lambda:int(time.monotonic()-started>2),1000)
    try:
        con.execute('EXPLAIN '+sql).fetchone()
        return ''
    except sqlite3.Error as exc:
        message=str(exc)
        if any(w in message.lower() for w in ('interrupt','locked','busy','memory','disk i/o','malformed','unable to open')):
            raise RuntimeError('SQL validation infrastructure failure: '+message) from exc
        return message
    finally:con.close()


def conjunctions(node):
    if isinstance(node,exp.And):return conjunctions(node.left)+conjunctions(node.right)
    if isinstance(node,exp.Paren):return conjunctions(node.this)
    return [node] if node is not None else []


def bind_fk_equalities(tree,path):
    """Bind ambiguous local columns only when all owners are equal in this inner join.

    Schema alone is insufficient: the actual query must contain a positive join
    equality for each declared-FK edge. Outer joins and derived sources abstain.
    """
    con=sqlite3.connect(f'file:{Path(path).resolve()}?mode=ro',uri=True)
    try:
        tables=[x[0] for x in con.execute("SELECT name FROM sqlite_master WHERE type='table'")]
        fields={t.lower():{r[1].lower() for r in con.execute('PRAGMA table_info("'+t.replace('"','""')+'")')} for t in tables}
        fks=set()
        for t in tables:
            for row in con.execute('PRAGMA foreign_key_list("'+t.replace('"','""')+'")'):
                if row[4]:fks.add(frozenset(((t.lower(),row[3].lower()),(row[2].lower(),row[4].lower()))))
    finally:con.close()
    fixed=tree.copy();proofs=[]
    for select in fixed.find_all(exp.Select):
        joins=select.args.get('joins') or []
        if any(j.args.get('side') or j.args.get('method') or j.args.get('using') or str(j.args.get('kind') or '').upper() not in ('','INNER','CROSS') for j in joins):continue
        source=select.args.get('from_')
        if (source and not isinstance(source.this,exp.Table)) or any(not isinstance(j.this,exp.Table) for j in joins):continue
        local=[t for t in select.find_all(exp.Table) if t.find_ancestor(exp.Select) is select]
        aliases={t.alias_or_name.lower():t.name.lower() for t in local}
        if any(t not in fields for t in aliases.values()):continue
        parent={}
        def find(x):
            parent.setdefault(x,x)
            while parent[x]!=x:x=parent[x]
            return x
        edges=[]
        where=select.args.get('where');conditions=conjunctions(where.this if where else None)
        for join in joins:conditions+=conjunctions(join.args.get('on'))
        for p in conditions:
            if not isinstance(p,exp.EQ) or not isinstance(p.left,exp.Column) or not isinstance(p.right,exp.Column):continue
            a,b=p.left,p.right
            if a.table.lower() not in aliases or b.table.lower() not in aliases:continue
            ak,bk=(a.table.lower(),a.name.lower()),(b.table.lower(),b.name.lower())
            edge=frozenset(((aliases[ak[0]],ak[1]),(aliases[bk[0]],bk[1])))
            if edge not in fks:continue
            parent[find(ak)]=find(bk);edges.append(p.sql(dialect='sqlite'))
        projected_aliases={p.alias.lower() for p in select.expressions if p.alias}
        for column in list(select.find_all(exp.Column)):
            if column.find_ancestor(exp.Select) is not select or column.table or column.name.lower() in projected_aliases:continue
            name=column.name.lower();owners=[(a,name) for a,t in aliases.items() if name in fields[t]]
            if len(owners)<2 or len({find(o) for o in owners})!=1:continue
            chosen=min(owners)[0]
            column.set('table',exp.to_identifier(chosen))
            proofs.append(dict(column=name,bound_alias=chosen,owners=[a for a,_ in owners],actual_declared_fk_equalities=edges))
    return fixed,proofs


def validate_sql(sql,path,policy='strict'):
    if policy not in ('strict','fk'):raise ValueError('Unknown parser policy '+policy)
    sql=clean_sql(sql)
    if not sql:return SQLValidation(error='empty SQL')
    try:
        queries=sqlglot.parse(sql,read='sqlite')
        if len(queries)!=1 or not isinstance(queries[0],(exp.Select,exp.SetOperation)):
            return SQLValidation(error='exactly one SELECT/WITH query required')
        tree=queries[0]
        if any(isinstance(n,(exp.Insert,exp.Update,exp.Delete,exp.Create,exp.Drop)) for n in tree.walk()):
            return SQLValidation(error='non-read-only query')
    except sqlglot.errors.SqlglotError as exc:return SQLValidation(error='SQL syntax: '+str(exc))
    error=compile_query(sql,path)
    if not error:return SQLValidation(sql=sql)
    if policy=='fk' and 'ambiguous column name' in error.lower():
        bound,proofs=bind_fk_equalities(tree,path)
        if proofs:
            candidate=bound.sql(dialect='sqlite');remaining=compile_query(candidate,path)
            if not remaining:return SQLValidation(sql=candidate,repairs=proofs)
    return SQLValidation(error=error)
