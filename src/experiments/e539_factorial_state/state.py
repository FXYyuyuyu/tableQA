"""Independent relational and answer-state interfaces for online generation."""
from functools import lru_cache
import os
import re
import sys
from pathlib import Path

from sqlglot import exp, parse
from sqlglot.errors import SqlglotError

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'e477_seven_call_evidence'))
from e477_components import catalog, execute, key

MODES={'C00':(), 'C10':('R',), 'C01':('A',), 'C11':('R','A')}
ADD=re.compile(r'\b(?:also (?:show|give|list|include|display|provide|return)|(?:show|give|list|display) (?:me )?also|(?:add|include).{0,40}\b(?:column|field)|(?:update|extend|add to|include in) (?:this|that|the|our) (?:list|result|table)|and (?:also )?(?:show|include|display)|as well|in addition)\b',re.I)
REFER=re.compile(r'\b(?:among (?:these|those|them)|of (?:these|those|them|the same)|from (?:these|those)|(?:this|that|the same|the previous) (?:list|group|set|result|table)|for each of them)\b',re.I)
SAME_OP=re.compile(r'\b(?:same (?:statistic|calculation|breakdown|measure|way|for)|likewise for|repeat (?:that|this) for)\b',re.I)
SORT=re.compile(r'\b(?:sort|order|rank)\b',re.I)
RESET=re.compile(r'\b(?:regardless|ignore|start over|different (?:question|topic)|instead of those|all those (?:who|with|on|in)|excluding|except|without|no longer)\b',re.I)
AGG=re.compile(r'\b(?:how many|count|number of|sum|total|average|mean|min(?:imum)?|max(?:imum)?|most|least|earliest|latest|highest|lowest)\b',re.I)
RANK_WORD=re.compile(r'\b(?:sort|order|top|first|last|highest|lowest|earliest|latest|most|least)\b',re.I)
LINK=re.compile(r'\b(?:each|per|by|distinct|unique|different)\b',re.I)
ELLIPSIS=re.compile(r'\b(?:how|what) about\s+(?:for\s+)?',re.I)
NEW_ACTION=re.compile(r'\b(?:show|list|give|display|count|name|latest|oldest|average|just|only|sort|order|instead)\b',re.I)
AVG_REQUEST=re.compile(r'\b(?:average|mean)\b',re.I)
SUM_REQUEST=re.compile(r'\b(?:sum of|total(?: amount of| value of)?)\b',re.I)
COUNT_REQUEST=re.compile(r'\b(?:how many|number of|count of)\b',re.I)
DISPLAY_REQUEST=re.compile(r'\b(?:show|give|provide|list|display|what (?:is|are))\s+(?:me\s+)?(?:the\s+)?(.+?)(?:\s+(?:of|for|that|which|with|in|where)\b|[?.!]|$)',re.I)
STOP={'what','are','were','the','is','was','with','who','for','this','list','from','that','where','which','show','give','please','have','and','each','name','number','does','can','you','how','many','their','there','them','all','only'}

def words(s):
    return [w[:-1] if len(w)>4 and w.endswith('s') else w for w in re.findall(r'[a-z0-9]+',str(s).casefold())]

def question(turn):
    parts=[p.strip() for p in turn.split('|') if p.strip()]
    if len(parts)>=3 and re.fullmatch(r'(?:yes|exactly|correct|yeah|sure)[ .!]*',parts[-1],re.I):
        return parts[-2]
    return parts[-1] if parts else turn

def present(text,value):
    return bool(words(value)) and (' '+' '.join(words(value))+' ') in (' '+' '.join(words(text))+' ')

def serial(node):
    return node.sql(dialect='sqlite',normalize=True) if node is not None else None

def snapshot(ds,db,sql):
    status,sig,_=execute(ds,db,sql)
    if status not in ('ok','empty'):
        return {}
    try:
        items=parse(sql,read='sqlite')
    except SqlglotError:
        return {}
    if len(items)!=1 or not isinstance(items[0],exp.Select):
        return {}
    tree=items[0]
    # Entire source and WHERE fragments retain subquery, alias and Boolean scope.
    # A CTE is unsupported here because its declarations would need separate provenance.
    if tree.args.get('with_'):
        return {}
    tables={t.name.casefold() for t in tree.find_all(exp.Table)}
    known={t.casefold() for t in catalog(ds,db)}
    if not tables or not tables<=known:
        return {}
    group=tree.args.get('group')
    order=tree.args.get('order')
    output=[serial(c.unalias()) for c in tree.expressions]
    filters=tree.args.get('where')
    literals=sorted({str(x.this) for x in filters.find_all(exp.Literal)}) if filters else []
    rel=dict(tables=sorted(tables),source=serial(tree.args.get('from_') or tree.args.get('from')),
             connectors=[serial(j) for j in tree.args.get('joins',[])],scope=serial(filters),literals=literals)
    answer=dict(output=output,grain='groups' if group else 'scalar' if any(
                   a.find(exp.AggFunc) for a in tree.expressions) else 'rows',distinct=bool(tree.args.get('distinct')),
                group=[serial(x) for x in group.expressions] if group else [],
                having=serial(tree.args.get('having')),
                order=[serial(x) for x in order.expressions] if order else [],
                limit=serial(tree.args.get('limit')),offset=serial(tree.args.get('offset')),
                aggregates=sorted({a.key for c in tree.expressions for a in c.find_all(exp.AggFunc)}))
    return dict(R=rel,A=answer,shape=dict(columns=sig[0],rows=len(sig[1])))

def needs(current,earlier):
    q=question(current)
    if RESET.search(q):
        return {}
    if SAME_OP.search(q):
        return {'A':'repeat_operation'}
    if ADD.search(q):
        return {'R':'append_output','A':'append_output'}
    if REFER.search(q):
        return {'R':'keep_population',**({'A':'change_order'} if SORT.search(q) else {})}
    if ELLIPSIS.search(q) and len(words(q))<=12 and AGG.search(question(earlier)) and not NEW_ACTION.search(q):
        return {'A':'repeat_operation'}
    return {}

def signature(fragment):
    return tuple(words(fragment))

def relation_anchor(rel,q):
    return {v.casefold() for v in rel['literals'] if len(str(v))>=2 and present(q,v)}

def delta(interface,old,peer,earlier,operation):
    old=old or {}
    if interface=='R':
        grounded=relation_anchor(peer,earlier)
        if not grounded or not (grounded-relation_anchor(old,earlier) if old else grounded):
            return None
        if old and set(old['tables']).isdisjoint(peer['tables']):
            return None
        return 'scope '+str(peer['scope'])
    # The recipient is missing a previous operation or a named output. Keep the
    # exact expression with its grain and grouping dependencies.
    own_outputs=old.get('output',[])
    aggregates=set(peer['aggregates'])
    if aggregates and AGG.search(earlier):
        for c in peer['output']:
            match=[a for a in aggregates if re.search(rf'\b{a}\s*\(',c,re.I)]
            if any(a not in old.get('aggregates',[]) for a in match):
                return c
            if match and LINK.search(earlier) and re.search(r'\bdistinct\b',c,re.I) and not any(
                    re.search(r'\bdistinct\b',o,re.I) for o in own_outputs):
                return c
    def name(expr):
        return expr.split('.')[-1].strip('"')
    names={signature(name(c)) for c in own_outputs}
    named=[c for c in peer['output'] if signature(name(c)) not in names
           and len(words(name(c)))>0 and present(earlier,name(c))]
    if len(named)==1 and operation in ('append_output','change_order'):
        return named[0]
    if operation=='repeat_operation' and peer['distinct'] and not old.get('distinct') and LINK.search(earlier):
        return 'DISTINCT'
    return None

def route(nodes,current,earlier,tid,*,report_conflicts=False):
    required=needs(current,earlier)
    routed=[[] for _ in MODES]
    conflicts=[]
    if not required:
        return (routed,conflicts) if report_conflicts else routed
    for recipient,rights in enumerate(MODES.values()):
        node=nodes[recipient]
        for interface in rights:
            if interface not in required:
                continue
            operation=required[interface]
            options={}
            for sender,peer in enumerate(nodes):
                if sender==recipient or not peer or not peer.get(interface):
                    continue
                if node and set(peer['R']['tables']).isdisjoint(node['R']['tables']):
                    continue
                fact=delta(interface,node.get(interface),peer[interface],question(earlier),operation)
                if not fact:
                    continue
                if os.getenv('E539_GROUNDED')=='1' and not grounded_state(interface,peer,fact,question(earlier),operation):
                    continue
                state=peer[interface]
                dependency=({'R':peer['R']} if interface=='A' and operation!='repeat_operation' else
                            {'entities':peer['R']['tables'],'input_grain':peer['A']['grain']})
                proposal=dict(interface=interface,operation=operation,from_turn=tid-1,quote=question(current),
                              witness=question(earlier),fact=fact,state=state,dependencies=dependency,sender=sender)
                # Competing scopes and grouping specifications stay private until the utterance resolves them.
                label=(str(state),str(dependency))
                options.setdefault(label,proposal)
            if len(options)==1:
                routed[recipient].append(next(iter(options.values())))
            elif len(options)>1:
                conflicts.append(dict(recipient=recipient,interface=interface,alternatives=list(options.values())))
    return (routed,conflicts) if report_conflicts else routed

def grounded_state(interface,node,fact,previous,operation):
    if interface=='R':
        return node['shape']['rows']>0
    if fact=='DISTINCT':
        return bool(re.search(r'\b(?:unique|distinct|different)\b',previous,re.I))
    match=re.match(r'\s*(avg|sum|count|min|max)\s*\(',fact,re.I)
    if match:
        target=next((op for op,p in [('avg',AVG_REQUEST),('count',COUNT_REQUEST),('sum',SUM_REQUEST)]
                     if p.search(previous)),None)
        return match[1].lower()==target
    display=DISPLAY_REQUEST.search(previous)
    return bool(display and present(display[1],fact.split('.')[-1].strip('"')))
