"""Read Boolean WHERE scopes from archived SQL and compare them in SQLite."""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import re
import sys

from sqlglot import parse_one

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'e537_peer_edit_ceiling'))
from edits import bound, exp, execute, includes, key, latest, known_value, OPERATORS, COMPARISON, COMPARE_WORDS

MAX_BRANCHES=32
PAIR=re.compile(r'\b(?:these|those|the same)\s+(?:two|both)\s+(?P<object>[\w -]+?)(?=[?.!,]|$)',re.I)
KEEP=re.compile(r'\b(?:of (?:these|those|them)|among (?:these|those|them)|'
                r'from (?:these|those)|(?:this|that|the (?:same|previous)) (?:list|group|set|selection)|'
                r'the same (?:ones|people|students|customers)|their|its|his|her|these|those)\b',re.I)
CHANGE=re.compile(r"\b(?:instead|except|exclude|excluding|without|rather|replace|switch|different|"
                  r"ignore|regardless|other than|who (?:doesn't|don't|didn't|do not|did not|does not))\b",re.I)
ACTION=re.compile(r'^(?:please\s+)?(?:show|display|list|give|provide|what|which|who|how many|'
                  r'count|include|add|sort|order|update|filter|for|of|among|and)\b',re.I)
REPLACE=re.compile(r"\b(?:instead|replace|switch|change|rather)\b",re.I)

@dataclass(frozen=True,order=True)
class Atom:
    column: str
    sql: str
    value: str

def simplify(branches):
    """Absorption preserves the set of rows where the filter is SQL TRUE."""
    unique=set(map(frozenset,branches))
    return frozenset(row for row in unique if not any(other<row for other in unique))

def atom(expr):
    allowed=(*OPERATORS.values(),exp.NEQ,exp.Is,exp.Like)
    if not isinstance(expr,allowed) or not isinstance(expr.left,exp.Column) or not expr.left.table:
        return None
    if not isinstance(expr.right,(exp.Literal,exp.Null,exp.Boolean)):
        return None
    return Atom(key(expr.left),key(expr),str(expr.right.this) if isinstance(expr.right,exp.Literal) else '')

def branches(node):
    if node is None:
        return frozenset({frozenset()})
    if isinstance(node,exp.Paren):
        return branches(node.this)
    if isinstance(node,(exp.And,exp.Or)):
        left,right=branches(node.left),branches(node.right)
        if left is None or right is None or len(left)*len(right)>MAX_BRANCHES:
            return None
        if isinstance(node,exp.Or):
            return simplify(left|right)
        return simplify(a|b for a in left for b in right)
    if isinstance(node,exp.In) and isinstance(node.this,exp.Column) and node.expressions and not node.args.get('query'):
        if len(node.expressions)>MAX_BRANCHES:
            return None
        rows=[atom(exp.EQ(this=node.this,expression=item)) for item in node.expressions]
        return simplify({value} for value in rows) if all(rows) else None
    if isinstance(node,exp.Between) and not node.args.get('symmetric'):
        both=[atom(operator(this=node.this,expression=node.args[k]))
              for operator,k in ((exp.GTE,'low'),(exp.LTE,'high'))]
        return simplify([both]) if all(both) else None
    item=atom(node)
    return simplify([{item}]) if item else None

def render(dnf):
    return [sorted(a.sql for a in row) for row in sorted(dnf,key=lambda r:sorted(r))]

def formula(dnf):
    return ' OR '.join('('+' AND '.join(row)+')' if row else '1' for row in render(dnf))

def cols(dnf):
    return {a.column for row in dnf for a in row}

@lru_cache(maxsize=4096)
def scrubbed_scope(ds,db,sql):
    tree=bound(ds,db,sql)
    if tree is None:
        return None
    where=tree.args.get('where')
    return tree,branches(where.this if where else None)

def declared_tables(tree):
    return {t.name.lower() for t in tree.find_all(exp.Table)}

def sourced(dnf,text):
    return bool(dnf) and all(any(a.value and includes(text,a.value) for a in group) for group in dnf)

def evidence(ds,db,history,slot,question):
    q,confirmation=latest(question)
    pair=PAIR.search(q)
    mention=KEEP.search(q)
    replacement=REPLACE.search(q)
    if not (pair or mention or replacement or confirmation):
        return None
    count=2 if pair else 1
    if len(history)<count:
        return None
    # Multiple groups are explicit references to the two preceding requests.
    # For an ordinary carry, earlier user wording can ground a still-active literal.
    parents=history[-count:]
    grounded=' '.join(latest(row['q'])[0] for row in history)
    options=[]
    support=[]
    common_tables=None
    frames=[]
    for row in parents:
        sql=row['slots'][slot]
        parsed=scrubbed_scope(ds,db,sql)
        if parsed is None or execute(ds,db,sql)[1] is None:
            return None
        tree,dnf=parsed
        if dnf is None or not cols(dnf) or any(tree.args.get(k) is not None for k in ('limit','offset','having')):
            return None
        text=latest(row['q'])[0]
        if not sourced(dnf,text if pair else grounded):
            return None
        tables=declared_tables(tree)
        if common_tables is not None and common_tables!=tables:
            return None
        common_tables=tables
        options.append(dnf)
        frames.append(tuple(key(tree.args.get(name)) for name in ('from_','joins')))
        support.append(dict(turn=row['tid'],quote=text,sql=sql,scope=render(dnf)))
    if len(set(frames))!=1:
        return None
    original=simplify(set().union(*options))
    if pair and (len(options[0])!=1 or len(options[1])!=1 or options[0]==options[1] or len(original)!=2):
        return None
    scope,mode,quote,obj=original,'retain',None,None
    if pair and not CHANGE.search(q):
        quote,obj=pair[0],pair['object']
    elif replacement or confirmation:
        # A replacement must identify exactly one historical atom, then retain
        # every surrounding branch. Only explicit comparisons and verified
        # values named in the latest confirmed or corrected request qualify.
        changes=set()
        compare=list(COMPARISON.finditer(q))
        for a in {a for branch in original for a in branch}:
            field=a.column.split('.')[-1].replace('"','')
            if len(compare)==1 and includes(q,field) and replacement:
                m=compare[0]
                operator=next(k for k,p in COMPARE_WORDS.items() if re.fullmatch(p,m['op'],re.I))
                updated=OPERATORS[operator](this=parse_one(a.column,read='sqlite'),expression=exp.Literal.number(m['value']))
                changes.add((a,atom(updated),m[0]))
            elif confirmation and re.search(r"\b(?:named|called|whose|for|of|in)\b",q,re.I) and a.value and not includes(q,a.value):
                pieces=a.column.replace('"','').split('.')
                if len(pieces)!=2 or not a.sql.startswith(a.column+" = '"):
                    continue
                table,column=pieces
                words=list(re.finditer(r"[\w]+(?:[-’'][\w]+)*",q))
                matches=[]
                for start in range(len(words)):
                    for stop in range(start+1,min(len(words),start+6)+1):
                        value=q[words[start].start():words[stop-1].end()]
                        if len(value)>=3 and known_value(ds,db,table,column,value):
                            matches.append((start,stop,value))
                maximal={v for i,j,v in matches if not any(s<=i and e>=j and (s,e)!=(i,j) for s,e,_ in matches)}
                if len(maximal)==1:
                    value=next(iter(maximal))
                    quoted=exp.Literal.string(value).sql(dialect='sqlite')
                    changes.add((a,Atom(a.column,f'{a.column} = {quoted}',value),q))
        if len(changes)==1:
            old,new,quote=next(iter(changes))
            if new is not None and old!=new:
                scope=simplify((branch-{old})|{new} if old in branch else branch for branch in original)
                mode,obj='replace',old.column
            else:
                return None
    elif mention and ACTION.search(q) and not CHANGE.search(q):
        quote,obj=mention[0],mention[0]
    if quote is None:
        return None
    return dict(source=slot,quote=quote,reference=obj,mode=mode,
                history=support,objects=sorted(cols(original)),scope=scope)

def evaluate(ds,db,sql,note):
    parsed=scrubbed_scope(ds,db,sql)
    if parsed is None or execute(ds,db,sql)[1] is None:
        return 'unknown'
    now,dnf=parsed
    expected=note['scope']
    columns=cols(expected)
    if dnf is None or not {c.split('.')[0].replace('"','') for c in columns}<=declared_tables(now):
        return 'unknown'
    projected=simplify(
        frozenset(a for a in branch if a.column in columns) for branch in dnf)
    if projected==expected:
        return 'support'
    # Look for a concrete disagreement in the current candidate's joined
    # population, without changing the candidate or its fixed pool.
    f=now.args.get('from_') or now.args.get('from')
    if not f:
        return 'unknown'
    joins=' '.join(j.sql(dialect='sqlite') for j in now.args.get('joins',[]))
    query=(f'SELECT 1 {f.sql(dialect="sqlite")} {joins} '
           f'WHERE (({formula(projected)}) IS TRUE) <> (({formula(expected)}) IS TRUE) LIMIT 1')
    mode,_,_=execute(ds,db,query)
    return 'exclude' if mode=='ok' else 'unknown'

def public(note):
    return dict(note,scope=render(note['scope']))
