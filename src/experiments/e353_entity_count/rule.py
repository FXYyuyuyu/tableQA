import re,sys
from pathlib import Path
import sqlglot
from sqlglot import exp
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT),str(ROOT/'src/experiments/e346_evidence_filter'),str(ROOT/'src/experiments/e278_train_testsuite')]
from rules import schema_fields,execute,parse
from eval.exec_eval import postprocess,remove_distinct

def singular(s):
 if s.endswith('ies'):return s[:-3]+'y'
 if s.endswith('s') and not s.endswith('ss'):return s[:-1]
 return s

def counted_phrase(q):
 if re.search(r'\b(each|per|every|by)\b',q,re.I):return None
 m=re.search(r'\b(?:how many|number of)\s+(?:the\s+)?(?:(?:total|different|distinct)\s+)*(.+?)(?=\s+(?:are|is|have|has|had|do|does|did|with|who|that|which|were|was|in|from|at|over|under|of|for|on|can|there)\b|[?.!,]|$)',q,re.I)
 return {singular(x) for x in re.findall(r'[a-z]+',m.group(1).lower())} if m else None

def structural(sql,db,q):
 phrase=counted_phrase(q)
 if not phrase:return None
 t=parse(sql)
 if not isinstance(t,exp.Select) or len(list(t.find_all(exp.Select)))!=1:return None
 if any(t.args.get(k) for k in ['order','limit','offset','with','with_','distinct']):return None
 if len(t.expressions)!=1:return None
 a=t.expressions[0];a=a.this if isinstance(a,exp.Alias) else a
 if not isinstance(a,exp.Count):return None
 group=t.args.get('group');having=t.args.get('having')
 if not group or len(group.expressions)!=1 or not isinstance(group.expressions[0],exp.Column) or not having or not list(having.find_all(exp.Count)):return None
 fields,pks,fks=schema_fields(db);key=group.expressions[0]
 aliases={x.alias_or_name.lower():x.name.lower() for x in t.find_all(exp.Table)}
 if key.table:owner=aliases.get(key.table.lower())
 else:
  owners=[tb for tb in aliases.values() if key.name.lower() in fields.get(tb,set())];owner=owners[0] if len(owners)==1 else None
 if not owner:return None
 entities=[]
 if pks.get(owner)=={key.name.lower()}:entities.append(owner)
 entities.extend(parent for child,c,parent,p in fks if child==owner and c==key.name.lower() and pks.get(parent)=={p})
 matches=[tb for tb in set(entities) if {singular(w) for w in re.findall(r'[a-z]+',tb.replace('_',' ').lower())}<=phrase]
 if len(matches)!=1:return None
 inner=t.copy();inner.set('expressions',[key.copy()])
 pred=exp.Not(this=exp.Is(this=key.copy(),expression=exp.Null()))
 wh=inner.args.get('where');inner.set('where',exp.Where(this=exp.and_(wh.this.copy(),pred) if wh else pred))
 outer=exp.select(exp.Count(this=exp.Star())).from_(exp.Subquery(this=inner,alias=exp.TableAlias(this=exp.to_identifier('counted_entities'))))
 return dict(sql=outer.sql(dialect='sqlite'),entity=matches[0],key=key.sql())

def prove(sql,p,db,index,all_sql):
 import gen as G
 import sqlite3,time
 norm=lambda s:remove_distinct(postprocess(s));lits=G.sql_literals(all_sql);different=0
 for k in range(8):
  con=G.build(db,lits,f'e353-{index}-{k}')
  try:
   def run(s):
    start=time.monotonic();con.set_progress_handler(lambda:int(time.monotonic()-start>3),10000);rows=con.execute(norm(s)).fetchmany(20001)
    if len(rows)>20000:raise OverflowError('row cap')
    return sorted(tuple(map(repr,row)) for row in rows)
   old=run(sql);new=run(p['sql'])
   if len(new)!=1 or len(new[0])!=1:return None
   different+=old!=new
  except (sqlite3.Error,OverflowError):return None
  finally:con.close()
 return dict(p,proof=dict(inference_copies=8,changed_copies=different)) if different>=2 else None
