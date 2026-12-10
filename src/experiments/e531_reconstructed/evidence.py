"""Build transferable SQL observations with physical column provenance."""
import re
import sys
from pathlib import Path

from sqlglot import exp

BASE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE/'e477_seven_call_evidence'))
from e477_components import bound, execute, predicates
sys.path.insert(0,str(BASE/'e526_specialized_trio'))
from disagreement_audit import fields
from policy526 import request_text

REFERENCE=re.compile(r'\b(?:of these|among them|these|those|their|them|its|that (?:one|person|party|city|school|record|customer)|same|also|his|her|what about|how about)\b',re.I)
RESET=re.compile(r'\b(?:instead|without|exclude|excluding|except|other than|different|regardless|no longer)\b',re.I)
ROLE_NAMES={'project':'returned','where':'filtered','group':'grouped','order':'ranked','having':'group-filtered'}
GENERIC={'name','id','code','type','description','value','date','time','text','number','key','count','total','status'}

def words(value):
    return ' '.join(re.findall(r'[a-z0-9]+',str(value).lower()))

def mention(q,value):
    name=words(value)
    return bool(name) and f' {name} ' in f' {words(q)} '

def observations(ds,db,sql,execution):
    if execution[0] not in ('ok','empty'):
        return set()
    result={(ROLE_NAMES[role],f'{table}.{col}','') for table,col,role in fields(ds,db,sql)}
    tree=bound(ds,db,sql)
    if tree is not None:
        for expr in predicates(tree):
            if isinstance(expr,(exp.EQ,exp.GT,exp.GTE,exp.LT,exp.LTE)) and isinstance(expr.left,exp.Column) and isinstance(expr.right,exp.Literal):
                result.add((expr.key,f'{expr.left.table.lower()}.{expr.left.name.lower()}',expr.right.this))
    return result

def relevant(fact,q):
    role,col,val=fact
    name=words(col.split('.')[-1])
    return (len(words(val))>=3 and mention(q,val)
            or name not in GENERIC and len(name)>=3 and mention(q,name))

def card(v):
    role,col,value=v
    result=dict(role=role,field=col)
    if value:
        result['value']=value
    return result

def select_message(ds,db,did,tid,question,now,previous,earlier):
    q=request_text(question)
    a,b=[execute(ds,db,s) for s in now]
    if any(r[0] not in ('ok','empty') for r in (a,b)) or a[1]==b[1]:
        return [],[]
    obs=[observations(ds,db,sql,r) for sql,r in zip(now,(a,b))]
    delta=obs[0]^obs[1]
    matches=sorted(f for f in delta if relevant(f,q))
    # Send only the concrete clause roles that give rise to a named difference.
    columns={f[1] for f in matches}
    current=[dict(fields=[card(v) for v in sorted(o&delta) if v[1] in columns][:5]) for o in obs]
    if not matches:
        current=[]
    if (int(did)+tid)%2:
        current.reverse()
    previous_facts=[]
    if not REFERENCE.search(q) or RESET.search(q):
        return current,previous_facts
    prior=[observations(ds,db,s,execute(ds,db,s)) for s in previous]
    kinds={'eq','gt','gte','lt','lte','grouped','ranked','returned'}
    for j in range(2):
        candidates=(prior[j]-prior[1-j]) & delta
        for fact in sorted(candidates):
            if fact[0] in kinds and (relevant(fact,q) or relevant(fact,earlier)):
                previous_facts.append(dict(source=j,**card(fact)))
    return current,previous_facts[:2]

PROJECTION=re.compile(r"\b(?:show|display|give|list|return|what (?:is|are|was|were)|which)\b",re.I)
RANKING=re.compile(r"\b(?:earliest|latest|highest|lowest|fewest|most|least|minimum|maximum|first|last|sort|order|shortest|longest|youngest|oldest)\b",re.I)
COUNTING=re.compile(r"\b(?:how many|count|the number of|total number)\b", re.I)
SCOPE=re.compile(r"\b(?:among|of these|of those|only|just|same|all|other|also|except|excluding|without|with|where)\b",re.I)

def root_contract(sql):
    from sqlglot import parse_one
    from sqlglot.errors import SqlglotError
    try:
        tree=parse_one(sql,read='sqlite')
    except SqlglotError:
        return {}
    if not isinstance(tree,exp.Select):
        return {}
    limits=[v.expression.sql() for v in tree.find_all(exp.Limit) if v.expression]
    counts=[type(v.this).__name__ for v in tree.find_all(exp.Count)]
    extremes=[f.key for f in tree.find_all(exp.Min,exp.Max)]
    return dict(projection=len(tree.expressions),wildcard=any(isinstance(v.unalias(),exp.Star) or isinstance(v.unalias(),exp.Column) and v.is_star for v in tree.expressions),
                ranked=any(tree.find_all(exp.Order)),limits=limits,extrema=extremes,
                counted=counts,distinct=bool(tree.args.get('distinct')),grouped=bool(tree.args.get('group')))

def axis_messages(ds,db,did,tid,question,now,previous,earlier):
    current,prior=select_message(ds,db,did,tid,question,now,previous,earlier)
    q=request_text(question)
    # Preserve the precise card whenever it exists.
    if current and prior:
        return current,prior
    answers=[execute(ds,db,s) for s in now]
    if any(r[0] not in ('ok','empty') for r in answers) or answers[0][1]==answers[1][1]:
        return current,prior
    snapshots=[root_contract(s) for s in now]
    if not all(snapshots):
        return current,prior
    a,b=snapshots
    axes=[]
    for cue,contracts in ((PROJECTION,('projection','wildcard')),(RANKING,('ranked','limits','extrema')),
                          (COUNTING,('counted','distinct','grouped'))):
        if cue.search(q):
            axes.extend(k for k in contracts if a[k]!=b[k])
    extracted=[observations(ds,db,s,answer) for s,answer in zip(now,answers)]
    delta=extracted[0]^extracted[1]
    if SCOPE.search(q):
        clauses=[v for v in delta if v[0] in ('eq','gt','lt','gte','lte') and mention(q,v[2])]
        if clauses:
            axes.append('qualifying_conditions')
    if axes and not current:
        current=[]
        for i,s in enumerate(snapshots):
            card_body={k:s[k] for k in axes if k in s}
            observed=[
                card(f) for f in sorted(extracted[i]&delta)
                if (f[0]=='returned' and 'projection' in axes
                    or f[0]=='ranked' and any(k in axes for k in ('ranked','limits','extrema'))
                    or f[0] in ('eq','gt','lt','gte','lte') and 'qualifying_conditions' in axes and mention(q,f[2]))
            ]
            if observed:
                card_body['fields']=observed[:4]
            current.append(card_body)
        if (int(did)+tid)%2:
            current.reverse()
    if not prior and current and REFERENCE.search(q) and not RESET.search(q):
        actual=[execute(ds,db,s) for s in previous]
        before=[root_contract(s) if a[0]=='ok' else {} for s,a in zip(previous,actual)]
        # Previous answers can support an explicit inherited ranking axis by a
        # matching structural operation even if the field is implicit now.
        if all(before) and RANKING.search(earlier):
            for j,p in enumerate(before):
                other=before[1-j]
                if p['limits']==['1'] and p['ranked'] and not other['limits'] and snapshots[j]['limits']==['1'] and snapshots[j]['ranked'] and snapshots[1-j]['extrema']:
                    same_rank={f for f in (extracted[j]&observations(ds,db,previous[j],actual[j])) if f[0]=='ranked'}
                    for f in sorted(same_rank)[:1]:
                        prior.append(dict(source=j,previous_limit=1,**card(f)))
        if not prior and all(a[0]=='ok' for a in actual) and actual[0][1]!=actual[1][1]:
            prior_fields=[observations(ds,db,s,e) for s,e in zip(previous,actual)]
            for j,old in enumerate(prior_fields):
                preserved=(old-prior_fields[1-j]) & extracted[j] & delta
                for f in sorted(preserved):
                    role,col,value=f
                    named=mention(earlier,col.split('.')[-1]) or bool(value and mention(earlier,value))
                    if role in ('eq','gt','lt','gte','lte','grouped','ranked') and named:
                        prior.append(dict(source=j,**card(f)))
            if not prior and PROJECTION.search(earlier) and (COUNTING.search(q) or PROJECTION.search(q)):
                for j,old in enumerate(prior_fields):
                    old_returned={f[1] for f in old if f[0]=='returned'}
                    other_returned={f[1] for f in prior_fields[1-j] if f[0]=='returned'}
                    current_fields={f[1] for f in extracted[j]}
                    for col in sorted((old_returned-other_returned)&current_fields)[:2]:
                        prior.append(dict(source=j,role='previously_returned',field=col))
    return current,prior[:2]
