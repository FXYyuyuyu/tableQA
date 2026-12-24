"""Exploratory paired ablation on affirmative clarifications. Never use TS."""
from freeze import *
def columns(sql):
 try:t=parse_one(sql,read='sqlite')
 except Exception:return None
 if not isinstance(t,exp.Select) or len(list(t.find_all(exp.Select)))>1:return None
 if not all(isinstance(e.unalias(),exp.Column) for e in t.expressions):return None
 return {e.unalias().name.lower() for e in t.expressions},tuple(str(t.args.get(x)) for x in ('from','from_','joins','where','distinct','order','group','having','limit'))
def tokens(q):
 return {w.rstrip('s') for w in words(q)}
def match(name,q):
 fields=tokens(name)
 return fields<=tokens(q) or ('id' in fields and 'id' in tokens(q) and len(fields)==2)
data=read(D/(prefix+'blind.json'))
for r in data:
 default=r['actions']['strict']
 r['actions']=dict(strict=default,confirmed=default,corroborated=default)
 parts=[x.strip() for x in r['q'].lower().split('|')]
 if len(parts)<3 or not re.fullmatch(r'(yes|correct|right|yeah|sure)([, ]+(please|i do))?[.! ]*',parts[-1]):continue
 q=parts[-2]
 if re.search(r'\b(or|not|except|instead)\b',q):continue
 x,y=columns(r['base']),columns(r['other'])
 if not x or not y or x[1]!=y[1] or not x[0]<y[0]:continue
 extra=y[0]-x[0]
 if not all(match(c,q) for c in extra):continue
 r['actions']['confirmed']='other'
 if r['c']>=0 and r['c']!=r['a'] and all(match(c,r['rewrite']) for c in extra):r['actions']['corroborated']='other'
 print(r['arm'],r['ds'],r['key'],extra,r['actions'])
(D/(prefix+'confirmed.json')).write_text(json.dumps(data))
