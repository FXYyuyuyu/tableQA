"""Transfer only wholly grounded previous conjuncts to the current query's table binding."""
from contextlib import closing
import re
import sqlite3
from sqlglot import exp
from rowset import literal,describe

ANCHOR=re.compile(r"\b(their|these|those|them|ones|they|its|his|her|that|this|previous|those|it|the list|the results?|sort|reorder|filter|restrict|narrow|order them|order by|descending|ascending)\b",re.I)
DECISION="""Decide whether the final request continues the earlier population and requires ALL of the listed previous restrictions, even though the current independently predicted SQL omitted them. The predictions may be wrong. Check the earlier user questions for the intended scope. An entity switch, substitution, reference to a value rather than the rows, or a reason to remove an old restriction requires reset. If unclear abstain. Only if all restrictions are required return {"population":"same" or "subset","anchor":"short verbatim words from the last user question referring to the earlier population or requesting a reordering"}. Otherwise return {"population":"reset"}. Return only JSON."""
COMPARISONS=(exp.EQ,exp.NEQ,exp.GT,exp.GTE,exp.LT,exp.LTE)


def and_parts(node):
    if isinstance(node,exp.Paren):
        return and_parts(node.this)
    if isinstance(node,exp.And):
        return and_parts(node.left)+and_parts(node.right)
    return [node]


def current_select(sql):
    from sqlglot import parse,errors
    try:
        stmts=parse(sql,read='sqlite') if sql else []
    except (ValueError,errors.SqlglotError):
        return None
    if len(stmts)==1 and isinstance(stmts[0],exp.Select):
        return stmts[0]
    return None


def propose(prev,sql,questions,schema,db):
    current_q=questions[-1].split('|')[-1].strip()
    if not prev or not ANCHOR.search(current_q):
        return None,'no_anchor'
    previous=describe(prev,schema)
    current=current_select(sql)
    if not previous or current is None or not current.args.get('from_'):
        return None,'unbound'
    old=previous.query
    if not old.args.get('where') or any(old.args.get(k) for k in ('joins','group','having','limit','offset')):
        return None,'no_simple_scope'
    if current.args.get('with_') or len(list(current.find_all(exp.Select)))!=1:
        return None,'unbound'
    table=old.args['from_'].this
    refs=[current.args['from_'].this]+[j.this for j in current.args.get('joins',[])]
    if not all(isinstance(t,exp.Table) and t.name.lower() in schema for t in refs):
        return None,'unbound'
    if len({t.alias_or_name.casefold() for t in refs})!=len(refs):
        return None,'unbound'
    targets=[t for t in refs if t.name.casefold()==table.name.casefold()]
    if len(targets)!=1 or any(j.side or j.method or j.kind not in ('','INNER') for j in current.args.get('joins',[])):
        return None,'new_source'
    dest=targets[0]
    fieldnames={f.casefold() for f in schema[table.name.lower()]}
    restriction=current.args.get('where')
    parts=and_parts(restriction.this) if restriction else []
    if any(p.find(exp.Or) or p.find(exp.Not) for p in parts):
        return None,'conflict'
    def bound(col):
        if col.table:
            return col.table.casefold()==dest.alias_or_name.casefold()
        matches=[t for t in refs if col.name.casefold() in {n.casefold() for n in schema[t.name.lower()]}]
        return len(matches)==1 and matches[0] is dest
    additions=[]
    prev_questions=' '.join(questions[:-1])
    for p in and_parts(old.args['where'].this):
        if not isinstance(p,COMPARISONS) or not isinstance(p.left,exp.Column) or not isinstance(p.right,exp.Literal):
            return None,'unsupported_condition'
        col=p.left
        if col.name.casefold() not in fieldnames or (col.table and col.table.casefold()!=table.alias_or_name.casefold()):
            return None,'unbound'
        def touches(part):
            return any(c.name.casefold()==col.name.casefold() and bound(c) for c in part.find_all(exp.Column))
        used=[x for x in parts if touches(x)]
        if used:
            if all(type(x) is type(p) and isinstance(x.left,exp.Column) and x.left.name.casefold()==col.name.casefold()
                   and bound(x.left) and x.right==p.right for x in used):
                continue
            return None,'conflict'
        if literal(str(p.right.this),prev_questions) is None:
            return None,'no_value_witness'
        cmp=p.copy()
        cmp.set('this',exp.column(col.name,table=dest.alias_or_name,quoted=True))
        additions.append(cmp)
    if not additions:
        return None,'already_present'
    proposal=current.where(*additions).sql(dialect='sqlite')
    try:
        with closing(sqlite3.connect(db.resolve().as_uri()+'?mode=ro',uri=True)) as con:
            con.execute('EXPLAIN QUERY PLAN '+proposal).fetchall()
    except sqlite3.Error:
        return None,'unavailable'
    return (proposal,[p.sql(dialect='sqlite') for p in additions]),'proposed'


def accepted(packet,question):
    if not isinstance(packet,dict) or packet.get('population') not in ('same','subset'):
        return False
    quote=packet.get('anchor')
    final=question.split('|')[-1]
    return isinstance(quote,str) and bool(quote.strip()) and quote.casefold() in final.casefold() and bool(ANCHOR.search(quote))
