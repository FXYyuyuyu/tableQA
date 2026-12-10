"""Reject ambiguous group keys and replace contradictory bounds in offspring."""
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
from functools import lru_cache
from math import inf

from sqlglot import exp
from e477_components import PARTS,binding,bound,key,plan,predicates,replace_where,signature
from e477_common import execute, ranked_groups


def interval(node):
    for comparison in (exp.EQ,exp.LT,exp.LTE,exp.GT,exp.GTE):
        if not isinstance(node,comparison):
            continue
        left,right=node.left,node.right
        if not isinstance(left,exp.Column) or not isinstance(right,exp.Literal):
            return None
        if right.is_string:
            return (key(left),right.this) if comparison is exp.EQ else None
        try:
            x=Decimal(right.this)
        except InvalidOperation:
            return None
        bounds={exp.EQ:(x,x,True,True),exp.LT:(-inf,x,False,False),exp.LTE:(-inf,x,False,True),
                exp.GT:(x,inf,False,False),exp.GTE:(x,inf,True,False)}
        return (key(left),*bounds[comparison])
    return None


def disjoint(a,b):
    if a is None or b is None or a[0]!=b[0] or len(a)!=len(b):
        return False
    if len(a)==2:
        return a[1]!=b[1]
    _,a0,a1,closed0,closed1=a
    _,b0,b1,closed2,closed3=b
    return a1<b0 or b1<a0 or (a1==b0 and not(closed1 and closed2)) or (b1==a0 and not(closed3 and closed0))


def tables(node):
    return {t.name.casefold() for t in node.find_all(exp.Table)}


def resolvable(node,available):
    if node is None:
        return True
    return all(c.table.casefold() in available for item in (node if isinstance(node,list) else [node])
               for c in item.find_all(exp.Column))


def group_safe(node):
    group=node.args.get('group')
    keys={key(x) for x in group.expressions} if group else set()
    keys={s for s in keys if s}
    if not group and next(node.find_all(exp.AggFunc),None) is None:
        return True
    for expr in node.expressions:
        value=expr.unalias()
        if key(value) in keys:
            continue
        for col in value.find_all(exp.Column):
            current=col
            while current is not value and not isinstance(current,exp.AggFunc):
                current=current.parent
            if not isinstance(current,exp.AggFunc) and key(col) not in keys:
                return False
        if isinstance(value,exp.Star):
            return False
    return True


def validate(ds,db,child,parents,previous):
    if not group_safe(child) or any(signature(child)==signature(p) for p in parents):
        return None
    sql=child.sql(dialect='sqlite')
    status,sig,_=execute(ds,db,sql)
    if status!='ok' or sig==previous[1] or not any(v!='None' for r in sig[1] for v in r):
        return None
    return sql


def transplant_v2(ds,db,raw,parents,previous):
    node=bound(ds,db,raw)
    if node is None or len(parents)<5:
        return None
    available=tables(node)
    result=node.copy()
    changes=[]
    peers=[p for p in parents if binding(p)==binding(node)]
    # Each predicate contributes one vote per slot across compatible bound tables.
    support=Counter(s for p in parents for s in {key(x) for x in predicates(p) if resolvable(x,available)})
    common={key(x):x for p in parents for x in predicates(p) if support[key(x)]>=5}
    own=predicates(node)
    keep=[x for x in own if key(x) in common or not any(disjoint(interval(x),interval(y)) for y in common.values())]
    items=list({key(x):x for x in [*keep,*common.values()]}.values())
    if set(map(key,items))!=set(map(key,own)):
        if not any(disjoint(interval(a),interval(b)) for i,a in enumerate(items) for b in items[:i]):
            replace_where(result,items)
            changes.append('filters')
    for part in ('group','order'):
        fields=PARTS[part]
        votes=defaultdict(list)
        for peer in peers:
            votes[tuple(key(peer.args.get(k)) for k in fields)].append(peer)
        winner=next((v[0] for v in votes.values() if len(v)>=5),None)
        if winner is None or all(key(result.args.get(k))==key(winner.args.get(k)) for k in fields):
            continue
        trial=result.copy()
        for k in fields:
            value=winner.args.get(k)
            trial.set(k,value.copy() if value is not None else None)
        if group_safe(trial):
            changes.append(part)
            result=trial
    accepted=validate(ds,db,result,parents,previous) if changes else None
    return {'op':'component','sql':accepted,'parts':changes} if accepted else None


def plan_v2(ds,db,corrected):
    states=[execute(ds,db,s) for s in corrected]
    groups=ranked_groups(ds,db,corrected,range(7))
    if not groups or len(groups[0])<3 or states[groups[0][0]][0]!='ok':
        return {}
    members={i:len(g) for g in groups for i in g}
    parents=[x for i,s in enumerate(corrected) if states[i][0]=='ok' and (x:=bound(ds,db,s)) is not None]
    actions={}
    for k,sql in enumerate(corrected):
        status=states[k][0]
        if status=='error' or (status=='empty' and members[k]==1) or (
                status=='ok' and members[k]==1 and len(groups[0])>=4):
            result=transplant_v2(ds,db,sql,parents,states[k])
            if result:
                actions[k]=result
    return actions
