"""Restrict evidence to simple select-project-join queries with exact history bindings."""
import authority as a
from build import prefix,H,read
from sqlglot import exp,parse_one
import re,json
def bindings(sql):
 try:s=parse_one(sql,read='sqlite')
 except Exception:return None
 if not isinstance(s,exp.Select) or len(list(s.find_all(exp.Select)))!=1:return None
 tables=list(s.find_all(exp.Table))
 aliases={t.alias_or_name.lower():t.name.lower() for t in tables}
 if len(set(aliases.values()))!=len(tables) or not tables:return None
 if any(s.args.get(k) for k in ('group','having','limit','offset','qualify','with','with_')) or s.find(exp.AggFunc):return None
 def col(c):
  if not isinstance(c,exp.Column):return None
  t=aliases.get(c.table.lower()) if c.table else next(iter(aliases.values())) if len(tables)==1 else None
  return (t,c.name.lower()) if t else None
 edges=set()
 for j in s.args.get('joins',[]):
  if j.side or j.kind not in ('','INNER','CROSS'):return None
  e=j.args.get('on')
  if not e or (isinstance(e,exp.Boolean) and e.this is True):continue
  if not isinstance(e,exp.EQ) or not col(e.left) or not col(e.right):return None
  edges.add(tuple(sorted((col(e.left),col(e.right)))))
 where=s.args.get('where');pred=set()
 if where:
  for z in where.this.flatten() if isinstance(where.this,exp.And) else [where.this]:
   if not isinstance(z,(exp.EQ,exp.GT,exp.LT,exp.GTE,exp.LTE,exp.NEQ)) or not col(z.left) or not isinstance(z.right,exp.Literal):return None
   pred.add((col(z.left),z.key,z.right.sql()))
 fields=[col(z.unalias()) for z in s.expressions]
 return set(aliases.values()),edges,pred,set(fields) if all(fields) else set()
def check(q,prev,left,right):
 q=q.lower().split('|')[-1].strip()
 if not re.search(r'\b(those|these|them|ones)\b',q) or re.search(r'\b(except|outside|other|instead|exclude|regardless|without)\b',q):return {}
 p,x,y=map(bindings,(prev,left,right))
 if not p or not x or not y:return {}
 ev={}
 def cmp(k,fn):
  u,v=fn(x),fn(y)
  if u!=v:ev[k]=1 if v else -1
 if p[2] and len(p[1])==len(p[0])-1:
  cmp('members',lambda c:all(p[i]<=c[i] for i in [0,1,2]))
 if p[3] and x[:3]==y[:3] and p[:2]==x[:2] and p[2]<x[2] and re.search(r'\b(show|give|which|list)\b',q):
  cmp('display',lambda c:p[3]<=c[3])
 return ev
if __name__=='__main__':
 a.check=check
 data=read(H/(prefix+'inputs.json'))
 for r in data:a.decide(r)
 (H/(prefix+'strict.json')).write_text(json.dumps(data))
