"""Recombine a grounded previous row source with a local edit from a current slot."""
import re
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

from sqlglot import exp

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'e484_ingredient_crossover'))
from run484 import execute, groups, mirror, schema, write
from common479 import last_request
from e477_components import bound, key, predicates, replace_where

REF = re.compile(r"\b(their|them|these|those|also|instead|same|previous|what about|how about|what of|its|his|her)\b",re.I)
UNSUPPORTED = re.compile(r"\b(count|how many|average|sum|maximum|minimum|highest|lowest|top|most|least|per|sort|order by|except|exclude|without|distinct|different|unique|or)\b",re.I)
ALIASES = {'fname':'first name','firstname':'first name','lname':'last name','lastname':'last name',
           'ids':'id','classroom':'class room','dob':'date of birth'}


def words(text):
    text = re.sub(r'([a-z])([A-Z])',r'\1 \2',text)
    raw = re.findall(r'[a-z0-9]+',text.lower())
    return ' '.join(ALIASES.get(w,w[:-1] if len(w)>3 and w.endswith('s') and not w.endswith('ss') else w) for w in raw)


def cited(name, question):
    value=words(name)
    return bool(value and (' '+value+' ') in (' '+words(question)+' '))


def literal(value, question):
    return bool(value and re.search(r'(?<!\w)'+re.escape(str(value))+r'(?!\w)',question,re.I))


@lru_cache(maxsize=8000)
def simple(ds,db,s):
    n=bound(ds,db,s)
    if n is None or any(n.args.get(k) for k in ('group','having','order','limit','offset','distinct','qualify')):
        return None
    if not all(isinstance(c.unalias(),exp.Column) and not c.unalias().is_star for c in n.expressions):
        return None
    if not all(isinstance(p,exp.EQ) and isinstance(p.left,exp.Column) and isinstance(p.right,exp.Literal)
               for p in predicates(n)):
        return None
    return n


def sources(node):
    return sorted(t.name.casefold() for t in node.find_all(exp.Table))


def project(node):
    return [c.unalias() for c in node.expressions]


def parallel(q0,q):
    a,b=set(words(q0).split()),set(words(q).split())
    return len(a&b)>=3 and len(a&b)/len(a|b)>=0.5


def bind_col(ds,db,tables,col):
    catalog=schema(ds,db)
    name=col.name.casefold()
    options=[(t,c) for t in tables for c in catalog[t] if words(c)==words(name)]
    if len(options)>1:
        options=[item for item in options if item[0]==col.table.casefold()]
    return exp.column(options[0][1],table=options[0][0],quoted=True) if len(options)==1 else None


def identity(n):
    # Canonical physical identifiers are already qualified. Discard output aliases only.
    return (tuple(sources(n)),tuple(sorted(key(j) for j in n.args.get('joins',[]))),
            tuple(sorted(key(x) for x in predicates(n))),
            tuple((x.table.casefold(),x.name.casefold()) for x in project(n)))


def combine(ds,db,prev,donor,history,q):
    tables=sources(prev)
    q0=history[-1]
    mentions=[t for t in tables if cited(t,q0)]
    oldcols=project(prev)
    prev_field=any(cited(c.name,q0) for c in oldcols)
    prior=predicates(prev)
    prev_values=[x.right.this for x in prior]
    if not (mentions or prev_field or any(literal(v,q0) for v in prev_values)):
        return None
    # Keep only predicates traceable to some user question in the observed prefix.
    if any(not any(literal(v,h) for h in history) for v in prev_values):
        return None
    cols=project(donor)
    named=all(cited(c.name,q) for c in cols)
    child=prev.copy()
    if named:
        new=[bind_col(ds,db,tables,c) for c in cols]
        if any(c is None for c in new):
            return None
        child.set('expressions',new)
    elif [words(c.name) for c in cols] != [words(c.name) for c in oldcols]:
        return None
    atoms=list(predicates(child))
    changes=[]
    for p in predicates(donor):
        if not literal(p.right.this,q):
            continue
        c=bind_col(ds,db,tables,p.left)
        if c is None:
            return None
        matches=[i for i,x in enumerate(atoms) if x.left.table.lower()==c.table.lower() and x.left.name.lower()==c.name.lower()]
        if len(matches)>1:
            return None
        if matches:
            j=matches[0]
            if atoms[j].right.this==p.right.this:
                continue
            if not literal(atoms[j].right.this,q0) or not (parallel(q0,q) or REF.search(q)):
                return None
            old=atoms[j].right.this
            atoms[j]=exp.EQ(this=c,expression=p.right.copy())
        else:
            if not cited(c.name,q):
                return None
            old=None
            atoms.append(exp.EQ(this=c,expression=p.right.copy()))
        changes.append([c.name,old,p.right.this])
    if not changes and (not named or [words(c.name) for c in cols]==[words(c.name) for c in oldcols]):
        return None
    replace_where(child,atoms)
    return child,dict(previous_tables=tables,previous_named_tables=mentions,
                      previous_fields=[c.name for c in oldcols if cited(c.name,q0)],
                      previous_literals=prev_values,requested_fields=[c.name for c in cols] if named else [],
                      changed_filters=changes)


def propose(ds,db,old,now,history,q,same_only=False):
    if not (REF.search(q) or parallel(history[-1],q)) or UNSUPPORTED.search(q):
        return 'outside_language',None
    before=[simple(ds,db,s) if execute(ds,db,s)[1] is not None else None for s in old]
    after=[simple(ds,db,s) if execute(ds,db,s)[1] is not None else None for s in now]
    products={}
    memo={}
    for i,p in enumerate(before):
        if p is None:
            continue
        for j,d in enumerate(after):
            if d is None or (same_only and i!=j):
                continue
            pair=(old[i],now[j])
            if pair not in memo:
                result=combine(ds,db,p,d,history,q)
                if result:
                    n,proof=result
                    s=n.sql(dialect='sqlite')
                    if execute(ds,db,s)[1] is not None:
                        memo[pair]=(identity(n),s,proof)
                    else:
                        memo[pair]=None
                else:
                    memo[pair]=None
            if memo[pair]:
                ident,s,proof=memo[pair]
                item=products.setdefault(ident,dict(sql=s,witness=proof,pairs=[]))
                item['pairs'].append([i,j])
    if len(products)!=1:
        return ('ambiguous' if products else 'no_supported_edit'),None
    item=next(iter(products.values()))
    if not same_only and not any(i!=j for i,j in item['pairs']):
        return 'no_cross_pair',None
    return 'unique',item


def build(ds,same_only=False):
    history=[]
    counts=Counter()
    events=[]
    for r in mirror(ds):
        q=last_request(r['q'])
        if r['tid']==0:
            history=[]
        if history:
            counts['followups']+=1
            gs=groups(ds,r['db'],r['sqls'])
            if len(gs)>1 and (len(gs[0])-len(gs[1])<=2 or execute(ds,r['db'],r['sqls'][gs[0][0]])[0]=='empty'):
                counts['disputed']+=1
                status,item=propose(ds,r['db'],old,r['sqls'],history,q,same_only)
                counts[status]+=1
                if item:
                    base=simple(ds,r['db'],r['selected'])
                    n=simple(ds,r['db'],item['sql'])
                    assert n is not None
                    # Compare cause of disagreement with grounded portion of the edit.
                    # A difference in SQL spelling or the same projections alone is insufficient.
                    evidence=item['witness']
                    proj_conflict=base is not None and evidence['requested_fields'] and [
                        (x.table.lower(),x.name.lower()) for x in project(base)] != [
                        (x.table.lower(),x.name.lower()) for x in project(n)]
                    filter_conflict=base is not None and any(not any(
                        p.left.name.lower()==c.lower() and p.right.this==v for p in predicates(base))
                        for c,_,v in evidence['changed_filters'])
                    item.update(did=r['did'],db=r['db'],tid=r['tid'],q=q,prev_q=history[-1],
                                replace=bool(proj_conflict or filter_conflict),
                                same_chain=any(i==j for i,j in item['pairs']))
                    events.append(item)
        history.append(q)
        old=r['sqls']
    tag='same_' if same_only else ''
    write(HERE/f'{tag}plan_{ds}.json',dict(counts=counts,events=events))
    print(ds,counts,'admitted',sum(x['replace'] for x in events),flush=True)


if __name__=='__main__':
    build(sys.argv[1],'--same' in sys.argv)
