"""A causal repair ledger, with identity-key multiset evidence rather than numeric coincidence."""
import importlib.util,re,sys,time,sqlite3
from collections import Counter
from pathlib import Path
from sqlglot import exp
R=Path(__file__).resolve().parents[3]
sp=importlib.util.spec_from_file_location('entity_count_source',R/'src/experiments/e353_entity_count/rule.py');E=importlib.util.module_from_spec(sp);sp.loader.exec_module(E)
from rules import parse,schema_fields,execute
from eval.exec_eval import remove_distinct,postprocess
WORDS=dict(zip('one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty'.split(),range(1,21)))

def match_table(phrase,table):return {E.singular(w) for w in re.findall(r'[a-z]+',table.lower().replace('_',' '))}<=phrase

def identity(col,tree,db):
 fields,pks,fks=schema_fields(db)
 tables=[t for t in tree.find_all(exp.Table) if t.find_ancestor(exp.Select) is tree]
 al={t.alias_or_name.lower():t.name.lower() for t in tables}
 if col.table:owner=al.get(col.table.lower())
 else:
  owners=[tb for tb in al.values() if col.name.lower() in fields.get(tb,set())];owner=owners[0] if len(owners)==1 else None
 if not owner:return []
 out=[]
 if pks.get(owner)=={col.name.lower()}:out.append(owner)
 out.extend(parent for child,c,parent,p in fks if child==owner and c==col.name.lower() and pks.get(parent)=={p})
 return list(set(out))

def contract(sql,db,q):
 phrase=E.counted_phrase(q);tree=parse(sql)
 if not phrase or not isinstance(tree,exp.Select) or len(tree.expressions)!=1:return None
 a=tree.expressions[0];a=a.this if isinstance(a,exp.Alias) else a
 if not isinstance(a,exp.Count) or isinstance(a.this,exp.Distinct):return None
 if any(tree.args.get(k) for k in ['group','having','order','limit','offset','distinct','with','with_']):return None
 fromkey='from_' if 'from_' in tree.args else 'from';frm=tree.args.get(fromkey)
 if not frm or tree.args.get('joins'):return None
 _,pks,_=schema_fields(db)
 if isinstance(frm.this,exp.Table):
  tab=frm.this;entity=tab.name.lower()
  if not match_table(phrase,entity) or len(pks.get(entity,set()))!=1:return None
  key=exp.column(next(iter(pks[entity])),table=tab.alias_or_name)
  if not isinstance(a.this,exp.Star):
   if not isinstance(a.this,exp.Column) or a.this.name.lower()!=key.name.lower():return None
  enum=tree.copy();enum.set('expressions',[key]);return dict(entity=entity,count_sql=sql,enumerator=enum.sql(dialect='sqlite'))
 if isinstance(frm.this,exp.Subquery) and isinstance(a.this,exp.Star) and not tree.args.get('where'):
  inner=frm.this.this
  if not isinstance(inner,exp.Select) or len(inner.expressions)!=1:return None
  key=inner.expressions[0];key=key.this if isinstance(key,exp.Alias) else key
  if not isinstance(key,exp.Column):return None
  entities=[tb for tb in identity(key,inner,db) if match_table(phrase,tb)]
  if len(entities)!=1:return None
  return dict(entity=entities[0],count_sql=sql,enumerator=inner.sql(dialect='sqlite'))
 return None

def reference_proposal(sql,db,q,previous):
 if not previous:return None
 m=re.search(r'\b(?:these|those)\s+(\d+|'+'|'.join(WORDS)+r')\b',q,re.I)
 if not m or re.search(r'\b(first|top|random|sample|any|at most|up to)\b',q,re.I):return None
 n=int(m.group(1)) if m.group(1).isdigit() else WORDS[m.group(1).lower()]
 t=parse(sql)
 if not isinstance(t,exp.Select) or any(t.args.get(k) for k in ['order','offset','with','with_']):return None
 lim=t.args.get('limit')
 if not lim or not isinstance(lim.expression,exp.Literal) or lim.expression.is_string or str(lim.expression.this)!=str(n):return None
 entity=previous['entity'];fields,pks,_=schema_fields(db)
 tables=[x for x in t.find_all(exp.Table) if x.find_ancestor(exp.Select) is t]
 found=[x for x in tables if x.name.lower()==entity]
 if len(found)!=1 or len(pks.get(entity,set()))!=1:return None
 anchor=found[0];aliases={x.alias_or_name.lower():x.name.lower() for x in tables}
 for p in t.expressions:
  col=p.this if isinstance(p,exp.Alias) else p
  if not isinstance(col,exp.Column):return None
  if col.table:
   if aliases.get(col.table.lower())!=entity:return None
  else:
   owners=[tb for tb in aliases.values() if col.name.lower() in fields.get(tb,set())]
   if owners!=[entity]:return None
 new=re.sub(r'\s+LIMIT\s+'+str(n)+r'\s*;?\s*$','',sql,flags=re.I)
 if new==sql:return None
 enum=t.copy();enum.set('limit',None);enum.set('distinct',None)
 enum.set('expressions',[exp.column(next(iter(pks[entity])),table=anchor.alias_or_name)])
 return dict(sql=new,n=n,entity=entity,current_keys=enum.sql(dialect='sqlite'),previous=dict(previous))

def proof(sql,p,db,index,all_sql):
 import gen as G
 norm=lambda s:remove_distinct(postprocess(s));prev=p['previous'];copies=0
 def checks(run,fn):
  scalar=run(fn(prev['count_sql']));oldkeys=run(fn(prev['enumerator']));newkeys=run(fn(p['current_keys']));full=run(fn(p['sql']));limited=run(fn(sql))
  if len(scalar)!=1 or len(scalar[0])!=1:return None
  value=scalar[0][0]
  if not isinstance(value,int) or value!=len(oldkeys) or len(full)!=value or Counter(map(tuple,oldkeys))!=Counter(map(tuple,newkeys)):return None
  return value,Counter(map(tuple,full))!=Counter(map(tuple,limited))
 def on_original(s):
  rows=execute(s,db)
  if rows is None:raise ValueError('original execution unknown')
  return rows
 try:
  for fn in [lambda s:s,norm]:
   c=checks(on_original,fn)
   if c is None or c[0]!=p['n']:return None
 except ValueError:return None
 lits=G.sql_literals(all_sql+[prev['count_sql'],prev['enumerator']])
 for k in range(8):
  con=G.build(db,lits,f'e355-{index}-{k}')
  try:
   def run(s):
    start=time.monotonic();con.set_progress_handler(lambda:int(time.monotonic()-start>3),10000);rows=con.execute(s).fetchmany(20001)
    if len(rows)>20000:raise OverflowError('row cap')
    return rows
   cs=[checks(run,fn) for fn in [lambda s:s,norm]]
   if any(c is None for c in cs):return None
   copies+=all(c[1] for c in cs)
  except (sqlite3.Error,OverflowError):return None
  finally:con.close()
 return dict(p,proof=dict(identity_multiset_copies=8,truncating_copies=copies)) if copies>=2 else None

def apply_table(table,ds,layer):
 ledger={};proofs=[]
 for i,t in enumerate(table):
  allsql=[c['sql'] for c in t['cands'] if c['sql']]
  for c in t['cands']:
   key=(str(t['did']),c['slot']);before=c['sql'];p=E.structural(before,t['db'],t['q'])
   if p:p=E.prove(before,p,t['db'],i,allsql)
   kind=None
   if p:kind='entity_count'
   else:
    p=reference_proposal(before,t['db'],t['q'],ledger.get(key))
    if p:p=proof(before,p,t['db'],i,allsql)
    if p:kind='reference_enumeration'
   if p:
    c['sql']=p['sql'];c['raw']=p['sql'];proofs.append(dict(dataset=ds,layer=layer,index=i,did=t['did'],tid=t['tid'],slot=c['slot'],db=t['db'],q=t['q'],before=before,after=p['sql'],kind=kind,evidence=p['proof'],entity=p['entity']))
   ledger[key]=contract(c['sql'],t['db'],t['q'])
 return table,proofs
