"""Use explicit scalar anaphora to distinguish candidates' inherited comparison anchors."""
import re
from collections import Counter
from functools import lru_cache

from sqlglot import exp,parse
from sqlglot.errors import SqlglotError

from e477_components import bound,key,predicates
from e477_common import execute

ANAPHOR=re.compile(
    r'\b(?P<direction>earlier|later|greater|higher|lower|less|smaller|more|fewer|older|younger)\s+than\s+'
    r'(?:(?:this|that)(?:\s+(?:date|year|number|value|amount|average|age|count|total|time))?|'
    r'the\s+(?:previous|above)\s+(?:date|year|number|value|amount|average|age|count|total|time))\b(?!\s+of\b)',
    re.I)
LOW={'earlier','lower','less','smaller','fewer','younger'}


@lru_cache(maxsize=4096)
def scalar(ds,db,sql):
    try:
        nodes=parse(sql,read='sqlite')
        if len(nodes)!=1 or not isinstance(nodes[0],exp.Select):
            return None
        parsed=nodes[0]
    except (SqlglotError,ValueError):
        return None
    sort,limit=parsed.args.get('order'),parsed.args.get('limit')
    simplified=parsed.copy()
    simplified.set('order',None)
    simplified.set('limit',None)
    node=bound(ds,db,simplified.sql(dialect='sqlite'))
    if (node is None or len(node.expressions)!=1 or node.args.get('distinct') or
            any(node.args.get(k) for k in ('group','having','offset','joins'))):
        return None
    c=node.expressions[0].unalias()
    if isinstance(c,(exp.Min,exp.Max,exp.Avg,exp.Count,exp.Sum)) and isinstance(c.this,exp.Column) and not (sort or limit):
        kind=c.key
        col=c.this
    elif isinstance(c,exp.Column) and sort is not None and limit is not None and limit.expression.name=='1':
        ordered=sort.expressions
        source=parsed.args.get('from') or parsed.args.get('from_')
        if (len(ordered)!=1 or not isinstance(ordered[0].this,exp.Column) or
                ordered[0].this.name.casefold() not in (c.name.casefold(),parsed.expressions[0].alias.casefold()) or
                ordered[0].this.table.casefold() not in ('',source.this.alias_or_name.casefold())):
            return None
        if not ordered[0].args.get('desc') and ordered[0].args.get('nulls_first'):
            return None
        kind='max' if ordered[0].args.get('desc') else 'min'
        col=c
    else:
        return None
    return (col.table.casefold(),col.name.casefold(),kind,tuple(sorted(map(key,predicates(node)))))


def compare_candidates(ds,db,sql,operator):
    try:
        statements=parse(sql,read='sqlite')
        if len(statements)!=1 or not isinstance(statements[0],exp.Select):
            return None
        root=statements[0]
    except (SqlglotError,ValueError):
        return None
    where=root.args.get('where')
    if where is None:
        return None
    candidates=[]
    for cmp in where.find_all(operator):
        if not (isinstance(cmp.left,exp.Column) and isinstance(cmp.right,exp.Subquery)):
            continue
        anchor=scalar(ds,db,cmp.right.this.sql(dialect='sqlite'))
        if anchor:
            candidates.append((cmp,anchor))
    if len(candidates)!=1 or len(list(where.find_all(exp.Subquery)))!=1:
        return None
    cmp,anchor=candidates[0]
    # The comparison field and the recalled field must match within each interpretation.
    lhs=cmp.left
    current_source=root.args.get('from') or root.args.get('from_')
    if (lhs.name.casefold()!=anchor[1] or current_source is None or
            not isinstance(current_source.this,exp.Table) or root.args.get('joins') or
            current_source.this.name.casefold()!=anchor[0]):
        return None
    cmp.set('this',exp.column('__recalled_field__'))
    cmp.set('expression',exp.Literal.number(0))
    for t in root.find_all(exp.Table):
        alias=t.alias_or_name.casefold()
        for col in root.find_all(exp.Column):
            if col.table.casefold() in ('',alias):
                col.set('table',None)
        t.set('alias',None)
    return anchor,key(root)


def decide(ds,row,chosen,system,prior):
    m=ANAPHOR.search(row['q'])
    if not m or not prior:
        return chosen
    db=row['db']
    previous=[s for q in prior if (s:=scalar(ds,db,q)) and execute(ds,db,q)[0]=='ok']
    counts=Counter(previous)
    if not counts or max(counts.values())<4:
        return chosen
    anchor=counts.most_common(1)[0][0]
    operator=exp.LT if m['direction'].casefold() in LOW else exp.GT
    old=compare_candidates(ds,db,chosen['sql'],operator)
    if old is None or old[0]==anchor:
        return chosen
    # A scope change requires separate evidence. Compare two readings of the same scope.
    if old[0][0]!=anchor[0] or old[0][2:]!=anchor[2:]:
        return chosen
    matches=[]
    for cand in row['cands']:
        if compare_candidates(ds,db,cand['sql'],operator)==(anchor,old[1]) and system.exq(cand['sql'],db) is not None:
            matches.append(cand)
    if not matches:
        return chosen
    return system.select(dict(row,cands=matches),prune=False,use_route=False)
