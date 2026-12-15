"""Single-component alternatives induced by a previous executable interpretation."""
import re
import sqlite3
import sys
from contextlib import closing
from functools import lru_cache
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'e477_seven_call_evidence'))
from e477_components import ROOT, binding, bound, catalog, exp, execute, key, predicates, replace_where

SHOW = r'(?:show(?: me)?|list|display|give(?: me)?|include|provide(?: me)?|add|return)'
ADD = re.compile(rf'\b(?:also\s+{SHOW}|{SHOW}\s+also|include|add)\s+(?P<fields>[^?!.]+)',re.I)
ONLY = re.compile(rf'\b(?:{SHOW}\s+(?:only|just)|(?:only|just)\s+{SHOW})\s+(?P<fields>[^?!.]+)',re.I)
INSTEAD = re.compile(rf'\b{SHOW}\s+(?P<fields>[^?!.]+?)\s+instead(?:\s+of\s+(?P<old>[^?!.]+))?',re.I)
REPLACE = re.compile(r'\breplace\s+(?P<old>.+?)\s+with\s+(?P<fields>[^?!.]+)',re.I)
REFERENCE = re.compile(r'\b(?:of these|of those|of them|among these|among those|among them|their|those|these|same|previous|this list|that list|also)\b',re.I)
RETAIN = re.compile(rf'\b(?:{SHOW}|what (?:are|is)|sort|order)\b',re.I)
EXCLUDE = re.compile(r'\b(?:instead|replace|ignore|without|excluding|except|no longer|different|other than|not|but|all)\b',re.I)
COMPARE_WORDS = {
    'gte':r'at least|no fewer than|no less than|at or above',
    'lte':r'at most|no more than|at or below',
    'gt':r'more than|greater than|higher than|older than|above|over',
    'lt':r'less than|lower than|fewer than|younger than|below|under',
    'eq':r'exactly|equal to',
}
OPERATORS = {cls.key:cls for cls in (exp.EQ, exp.GT,exp.GTE,exp.LT,exp.LTE)}
COMPARISON = re.compile(r'\b(?P<op>'+ '|'.join(f'(?:{pattern})' for pattern in COMPARE_WORDS.values())+
                        r')\s+(?P<value>-?\d+(?:\.\d+)?)(?![\w%]|\.\d)',re.I)
CONFIRM = re.compile(r'(?:yes|yeah|yep|right|exactly|correct|sure)(?:[,!. ]+(?:please|thanks|thank you))?[?!. ]*',re.I)
CLARIFY = re.compile(r'^(?:do|did)\s+you\s+mean\b|^are you (?:asking|referring)\b',re.I)
CORRECT = re.compile(r'^(?:no\b|actually\b|i (?:meant|mean)\b|rather\b)',re.I)
STOP = {'a','an','the','of','their','his','her','its','these','those','corresponding'}

def norm(value):
    return re.findall(r'[a-z0-9]+',str(value).casefold())

def includes(text,value):
    terms=norm(value)
    words=norm(text)
    return bool(terms) and any(words[i:i+len(terms)]==terms for i in range(len(words)))

def latest(question):
    parts = [p.strip() for p in question.split('|') if p.strip()]
    if len(parts)>=3 and CONFIRM.fullmatch(parts[-1]) and CLARIFY.search(parts[-2]):
        return parts[-2], parts[-1]
    if len(parts)>=3 and CORRECT.search(parts[-1]):
        return parts[-1], parts[-1]
    return parts[-1] if parts else question, None

def display_wording(question):
    for kind,pattern in [('add',ADD),('replace',REPLACE),('replace',INSTEAD),('replace',ONLY)]:
        match=pattern.search(question)
        if match:
            field=re.split(r'\b(?:for|from|where|with|along with|of (?:these|those|the|them)|as well)\b',
                           match['fields'],1,flags=re.I)[0]
            return kind,match[0],field,match.groupdict().get('old')
    ask = re.search(r"\bwhat (?:are|is) (?:their|its|his|her)\s+([^?!.]+)",question,re.I)
    if ask:
        return 'replace',ask[0],ask[1],None
    return None

def canonical_words(value):
    return tuple(w[:-1] if len(w)>3 and w.endswith('s') else w for w in norm(value) if w not in STOP)

def field_matches(text,column):
    return canonical_words(text)==canonical_words(column.name)

def physical(node):
    return {key(col):col for col in node.find_all(exp.Column) if col.table and not col.is_star}

def direct_outputs(node):
    cols = [c.unalias() for c in node.expressions]
    return cols if all(isinstance(c,exp.Column) and not c.is_star for c in cols) else []

def simple_filters(node):
    return [(i,p) for i,p in enumerate(predicates(node))
            if p.key in OPERATORS and isinstance(p.left,exp.Column) and isinstance(p.right,exp.Literal)]

def local_frame(node):
    return binding(node), tuple(sorted(map(key,predicates(node))))

def in_scope(node,column):
    return column.table.lower() in {t.name.lower() for t in node.find_all(exp.Table)}

@lru_cache(maxsize=2048)
def known_value(ds,db,table,column,value):
    dbl=ROOT/'data'/ds/'database'/db/(db+'.sqlite')
    quoted=lambda s: '"'+s.replace('"','""')+'"'
    with closing(sqlite3.connect(dbl.as_uri()+'?mode=ro',uri=True)) as con:
        return bool(con.execute(f'SELECT 1 FROM {quoted(table)} WHERE {quoted(column)} = ? LIMIT 1',(value,)).fetchone())

def display(ds, db, old, now, question):
    match=display_wording(question)
    if match is None or old.args.get('group') or now.args.get('group'):
        return
    op, quote, field, displaced=match
    past, current=direct_outputs(old),direct_outputs(now)
    order=now.args.get('order')
    if not current or (order and any(isinstance(o.this,exp.Literal) for o in order.expressions)):
        return
    sources=physical(old)
    tables=[t.name.lower() for t in old.find_all(exp.Table)]
    if len(tables)==1 and any(c.unalias().is_star for c in old.expressions):
        table=tables[0]
        for name in next((cols for t,cols in catalog(ds,db).items() if t.lower()==table),{}):
            col=exp.column(name.lower(),table=table)
            sources.setdefault(key(col),col)
    matches = [c for c in sources.values() if field_matches(field,c) and in_scope(now,c)]
    present = [c for c in current if field_matches(field,c)]
    if op=='add' and len(present)==1 and local_frame(now)==local_frame(old):
        before=set(map(key,past))
        current_keys=set(map(key,current))
        missing=[c for c in past if key(c) not in current_keys]
        if len(missing)==1 and current_keys-{key(present[0])}<=before:
            col=missing[0]
            return 'restore_display',quote,col,[col,*now.expressions],None
    if len(matches)!=1 or present:
        return
    col=matches[0]
    if op=='add':
        if local_frame(now)==local_frame(old) and set(map(key,current))==set(map(key,past)):
            return 'append_display',quote,col,[*now.expressions,col],None
        return
    replaced = [i for i,c in enumerate(current) if displaced and field_matches(displaced,c)]
    if not displaced and len(current)==1:
        replaced=[0]
    if len(replaced)==1:
        out=now.expressions.copy()
        out[replaced[0]]=col
        return 'replace_display',quote,col,out,current[replaced[0]]

def comparison(old, now, question, previous):
    current = simple_filters(now)
    nums=list(COMPARISON.finditer(question))
    if len(nums)==1:
        match=nums[0]
        operator=next(k for k,pattern in COMPARE_WORDS.items() if re.fullmatch(pattern,match['op'],re.I))
        target=exp.Literal.number(match['value'])
        parents=[p for _,p in simple_filters(old) if not p.right.is_string and in_scope(now,p.left)]
        named = [p for p in parents if includes(question,p.left.name)]
        options=named or (parents if REFERENCE.search(question) else [])
        if len({key(p.left) for p in options})==1:
            col=options[0].left
            conflicting=[(i,p) for i,p in current if key(p.left)==key(col)]
            if len(conflicting)==1:
                i,p=conflicting[0]
                if p.key!=operator or key(p.right)!=key(target):
                    edit=OPERATORS[operator](this=col.copy(),expression=target)
                    return 'replace_comparison',match[0],options[0],i,p,edit
        return
    if nums or not REFERENCE.search(question) or not RETAIN.search(question) or EXCLUDE.search(question):
        return
    if not set(t.name.lower() for t in old.find_all(exp.Table)) & set(t.name.lower() for t in now.find_all(exp.Table)):
        return
    existing={key(p) for p in predicates(now)}
    options=[]
    for _,p in simple_filters(old):
        if not in_scope(now,p.left) or key(p) in existing or any(key(p.left)==key(q.left) for _,q in current):
            continue
        if p.right.is_string and len(''.join(norm(p.right.this)))<3:
            continue
        if includes(previous,p.right.this):
            options.append(p)
    if len(options)==1:
        return 'keep_comparison',REFERENCE.search(question)[0],options[0],None,None,options[0]

def entity(ds,db,old,now,question,confirmation):
    if confirmation is None or re.search(r'\b(?:either|between| or |except|excluding|without)\b',question,re.I):
        return
    options=[]
    for prior in physical(old).values():
        if not in_scope(now,prior):
            continue
        for index,node in simple_filters(now):
            if node.key!='eq' or not node.right.is_string or key(prior)!=key(node.left) or includes(question,node.right.this):
                continue
            # Search spans from the newest user-confirmed wording against values
            # in the history-bound physical column. Require a unique maximal span.
            tokens = list(re.finditer(r"[\w]+(?:[-’'][\w]+)*",question))
            matches=[]
            for start in range(len(tokens)):
                for stop in range(start+1,min(start+6,len(tokens))+1):
                    value=question[tokens[start].start():tokens[stop-1].end()]
                    if len(value)<3 or norm(value) in (['the'],['yes'],['and'],['for'],['name']):
                        continue
                    if known_value(ds,db,prior.table,prior.name,value):
                        matches.append((start,stop,value))
            maximal={v for start,stop,v in matches if not any(a<=start and b>=stop and (a,b)!=(start,stop)
                                                              for a,b,_ in matches)}
            if len(maximal)==1:
                value=next(iter(maximal))
                edit=exp.EQ(this=prior.copy(),expression=exp.Literal.string(value))
                options.append(('replace_entity',value,prior,index,node,edit))
    if len(options)==1:
        return options[0]

def propose(ds,db,before,receiver,question,previous):
    past,current=bound(ds,db,before),bound(ds,db,receiver)
    if past is None or current is None or execute(ds,db,before)[1] is None or execute(ds,db,receiver)[1] is None:
        return []
    q,confirmation=latest(question)
    earlier=latest(previous)[0]
    candidates=[]
    entry=display(ds,db,past,current,q)
    if entry:
        operation,quote,history,columns,old=entry
        child=current.copy()
        child.set('expressions',[c.copy() for c in columns])
        candidates.append(('display',operation,quote,history,old,child,'expressions'))
    for category,entry in [('comparison',comparison(past,current,q,earlier)),
                           ('entity',entity(ds,db,past,current,q,confirmation))]:
        if not entry:
            continue
        operation,quote,history,index,old,new=entry
        items=predicates(current)
        if index is None:
            items.append(new)
        else:
            items[index]=new
        child=current.copy()
        replace_where(child,items)
        candidates.append((category,operation,quote,history,old,child,'where'))
    out=[]
    for typ,operation,quote,history,old,child,clause in candidates:
        other=[k for k in set(current.args)|set(child.args) if k!=clause]
        assert all(child.args.get(k)==current.args.get(k) for k in other)
        if key(child)!=key(current):
            sql=child.sql(dialect='sqlite')
            if execute(ds,db,sql)[1] is not None:
                out.append(dict(type=typ,operation=operation,quote=quote,confirmation=confirmation,
                                history_binding=key(history),recipient_component=key(old) or '(missing)',
                                new_component=key(child.args[clause]),allowed_clause=clause,sql=sql))
    return out
