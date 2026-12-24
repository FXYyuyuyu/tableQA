"""Post-hoc exploratory contract for answer shape under ranking and grouped counts."""
from freeze import *
def info(sql):
 try:s=parse_one(sql,read='sqlite')
 except Exception:return None
 if not isinstance(s,exp.Select) or len(list(s.find_all(exp.Select)))>1:return None
 aliases={x.alias_or_name.lower():x.name.lower() for x in s.find_all(exp.Table)}
 fields=[];owners=[];count=False
 for e in s.expressions:
  c=e.unalias()
  if isinstance(c,exp.Column):
   fields.append(c.name.lower())
   owners.append(aliases.get(c.table.lower(),next(iter(aliases.values())) if len(aliases)==1 else ''))
  elif isinstance(c,exp.Count):count=True
  else:return None
 g=s.args.get('group')
 subjects={aliases.get(e.table.lower()) for e in g.expressions if isinstance(e,exp.Column) and e.table} if g else set()
 return dict(fields=fields,owners=owners,count=count,ordered=bool(s.args.get('order')),limit=bool(s.args.get('limit')),group=bool(g),subjects=subjects)
def check(r):
 p,b,v=map(info,(r['prev'],r['base'],r['vote']))
 if not p or not b or not v or r['base']==r['vote']:return None
 q=r['q'].split('|')[-1].lower()
 if re.search(r'\b(also|include|add|instead|only show|as well)\b',q):return None
 def preserves(c):return p['fields']==c['fields'] and p['count']==c['count']
 if b['ordered'] and v['ordered'] and preserves(b) and not preserves(v):
  if re.search(r'\b(sort|order|ascending|descending)\b',q) and re.search(r'\b(them|those|these)\b',q):return 'sort'
  if b['limit'] and v['limit'] and re.search(r'\bwhich one\b',q):return 'rank'
 if all(c['group'] and c['count'] for c in [b,v]) and re.search(r'\b(each|per|every)\b',q) and b['subjects']==v['subjects'] and len(b['subjects'])==1:
  keys={f for f,o in zip(p['fields'],p['owners']) if o in b['subjects']}
  if keys and keys<=set(b['fields']) and not keys<=set(v['fields']):return 'group'
data=read(D/(prefix+'confirmed.json'))
for r in data:
 cur=r['actions']['strict']
 why=check(r) if cur=='vote' else None
 sc=r['rewrite'].lower()
 aligned=why and re.search(dict(sort=r'\b(ordered|order|sort|sorted|ascending|descending)\b',rank=r'\b(highest|most|lowest|least|largest|smallest|greatest|first|last)\b',group=r'\b(each|per|every)\b')[why],sc)
 r['actions'].update(no_rewrite='six' if why else r['actions']['confirmed'],protect='six' if why else cur,aligned='six' if aligned else cur,combined='six' if aligned else r['actions']['corroborated'])
 if why:print(r['ds'],r['arm'],r['key'],why,bool(aligned))
(D/(prefix+'deictic.json')).write_text(json.dumps(data))
