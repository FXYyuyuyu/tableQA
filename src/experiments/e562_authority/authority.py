"""Blind to TS. Evaluate obligations on the two submitted interpretations."""
import re,json
from build import H,read,prefix
import sqlglot
from sqlglot import exp
def shape(sql):
 try:s=sqlglot.parse_one(sql,read='sqlite')
 except Exception:return None
 if not isinstance(s,exp.Select):return None
 return dict(tables={x.name.lower() for x in s.find_all(exp.Table)},fields={x.name.lower() for x in s.expressions if isinstance(x,exp.Column)},agg=any(x.find(exp.AggFunc) for x in s.expressions),group=bool(s.args.get('group')),count=any(x.find(exp.Count) for x in s.expressions),filters={x.name.lower() for x in s.find_all(exp.Column) if x.find_ancestor(exp.Where)},order=bool(s.args.get('order')))
def check(q,prev,a,b):
 p,x,y=map(shape,(prev,a,b))
 if not all((p,x,y)):return {}
 q=q.lower().strip()
 last=q.split('|')[-1]
 rules={}
 def test(name,fn):
  u,v=fn(x),fn(y)
  if u!=v:rules[name]=1 if v else -1
 if re.search(r'\b(those|these|them|ones|the list|the table)\b',last) and not re.search(r'\b(instead|except|other|overall|regardless)\b',last):
  if re.search(r'\b(show (?:me )?(?:just |only )?those|give (?:me )?the ones|which (?:of |ones)|which ones|among|also (?:show|add|provide)|add .*to|sort|order)\b',last) and not re.search(r'\b(how many|what is|what are|names? of)\b',last):
   if p['fields'] and not p['agg']:
    test('display',lambda c:p['fields']<=c['fields'])
  if len(p['tables'])>=2 and p['filters'] and not p['agg']:
   test('members',lambda c:p['tables']<=c['tables'] and p['filters']<=c['filters'])
 if re.search(r'\bhow many\b',last) and not re.search(r'\b(each|every|per|by|respectively)\b',last):
  test('scalar',lambda c:c['agg'] and not c['group'])
 if re.search(r'\b(sort|order|ascending|descending)\b',last):
  test('order',lambda c:c['order'])
 return rules
def decide(r):
 a,b,c=r['a'],r['b'],r['c']
 base,vote,target=r['base'],r['vote'],r['target']
 def compare(x):return check(r['q'],r['prev'],base,x) if x else {}
 def verdict(ev):
  return next(iter(ev.values())) if len(set(ev.values()))==1 else 0
 v,p=compare(vote),compare(r['pac'])
 z=compare(target)
 veto=verdict(v)==-1 and verdict(p)==-1
 change=a>=0 and c>=0 and a!=c and b==a and target and verdict(z)==1 and verdict(p)==1
 strong='six' if veto else 'vote'
 other=r['pool'][r['other_slot']] if r['other_slot']!=None else None
 alt=compare(other)
 r.update(other=other,evidence=dict(vote=v,pac=p,target=z,other=alt),actions=dict(overlay='other' if verdict(alt)==1 and b==a else 'six' if verdict(v)==-1 else 'vote',veto=strong,authority='target' if change else 'vote',both='target' if change else strong,always='target' if a>=0 and b==a and a!=c and target else 'vote',program='six' if verdict(v)==-1 else 'vote',pure='other' if verdict(alt)==1 else 'six'))
if __name__=='__main__':
 data=read(H/(prefix+'inputs.json'))
 for r in data:decide(r)
 (H/(prefix+'frozen.json')).write_text(json.dumps(data,indent=1))
 for r in data:
  if r['arm']=='on0' and r['actions']['both']!='vote':print(r['ds'],r['key'],r['actions']['both'],r['evidence'])
