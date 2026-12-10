import re
from functools import lru_cache
import sqlglot
from sqlglot import exp

PRONOUN=re.compile(r"\b(he|she|him|her|his|they|them|their|these|those|this|it|its)\b",re.I)
EXTREME=re.compile(r"\b(most|least|highest|lowest|largest|smallest|earliest|latest|maximum|minimum)\b",re.I)
@lru_cache(maxsize=4096)
def parse(sql):
    try:
        ast=sqlglot.parse_one(sql,read='sqlite')
        return ast if isinstance(ast,exp.Select) else None
    except sqlglot.errors.SqlglotError:
        return None

def evidence(q,prev):
    if PRONOUN.search(q):return True
    if re.search(r'\bthat\s*(?:[?.!]*$|\s+(?:for|of|in|from|with|at|on|by|to)\b)',q,re.I):return True
    words=re.findall(r'\bthat\s+(\w+)',q.lower())
    if any(c.name.lower()==w for c in prev.find_all(exp.Column) for w in words):return True
    return bool(len(re.findall(r"[A-Za-z]+",q))<=10 and EXTREME.search(q) and prev.args.get('group'))

def bindings(ast):
    projected=[x.unalias() for x in ast.expressions]
    cols={x.name.lower() for x in projected if isinstance(x,exp.Column)}
    where=ast.args.get('where')
    pairs=set()
    if where:
        for eq in where.find_all(exp.EQ):
            if eq.find_ancestor(exp.Select) is not ast:continue
            for col,val in [(eq.left,eq.right),(eq.right,eq.left)]:
                if isinstance(col,exp.Column) and col.name.lower() in cols and isinstance(val,exp.Literal):
                    pairs.add((col.name.lower(),str(val.this).lower()))
    return pairs

def allow(q,previous,base,proposal):
    p,b,a=map(parse,[previous,base,proposal])
    if any(x is None for x in (p,b,a)):return 'parse_abstention'
    if not evidence(q,p):return 'no_reference'
    for _,v in bindings(a)-bindings(b):
        if not re.search(r'(?<!\w)'+re.escape(v)+r'(?!\w)',q,re.I):return 'bound_output'
    return 'use'
