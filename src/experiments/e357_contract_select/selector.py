import importlib.util,time,sqlite3,sys
from pathlib import Path
R=Path(__file__).resolve().parents[3]
sp=importlib.util.spec_from_file_location('typed_reference_contract',R/'src/experiments/e355_typed_reference/rule.py');T=importlib.util.module_from_spec(sp);sp.loader.exec_module(T)
from eval.exec_eval import postprocess,remove_distinct,result_eq


def aligned(p,kind,db,index,all_sql,candidates):
 import gen as G
 normal=lambda s:remove_distinct(postprocess(s));lits=G.sql_literals(all_sql)
 if kind=='reference':
  previous=p['previous'];lits=G.sql_literals(all_sql+[previous['count_sql'],previous['enumerator']])
 candidates=list(dict.fromkeys(candidates));active=set(candidates)
 def compare(run):
  refs={fn:run(fn(p['sql'])) for fn in [lambda s:s,normal]}
  # Keep the function objects in this local dictionary for the corresponding candidate executions.
  for s in list(active):
   for fn,ref in refs.items():
    got=run(fn(s))
    if ref is None or got is None or not result_eq(ref,got,False):active.discard(s);break
 compare(lambda s:T.execute(s,db))
 if not active:return set()
 for k in range(8):
  seed=f'e353-{index}-{k}' if kind=='count' else f'e355-{index}-{k}';con=G.build(db,lits,seed)
  try:
   def run(s):
    start=time.monotonic();con.set_progress_handler(lambda:int(time.monotonic()-start>3),10000)
    try:
     rows=con.execute(s).fetchmany(20001)
     return rows if len(rows)<=20000 else None
    except sqlite3.Error:return None
   compare(run)
  finally:con.close()
  if not active:break
 return active


class Selector:
 def __init__(self,S):self.S=S;self.ledger={};self.events=[];self.index=0
 def choose(self,t,info=None,*,resolve=None):
  i=self.index;self.index+=1;key=str(t['did']);S=self.S;details={};chosen=S.select(t,prune=False,use_route=False,info=details)
  before=chosen;all_sql=[c['sql'] for c in t['cands'] if c['sql']];p=T.E.structural(chosen['sql'],t['db'],t['q']);kind=None
  if p:p=T.E.prove(chosen['sql'],p,t['db'],i,all_sql)
  if p:kind='count'
  else:
   p=T.reference_proposal(chosen['sql'],t['db'],t['q'],self.ledger.get(key))
   if p:p=T.proof(chosen['sql'],p,t['db'],i,all_sql)
   if p:kind='reference'
  if p:
   matches=aligned(p,kind,t['db'],i,all_sql,[c['sql'] for c in t['cands'] if S.exq(c['sql'],t['db']) is not None])
   if matches:
    restricted=dict(t,cands=[c for c in t['cands'] if c['sql'] in matches]);chosen=S.select(restricted,prune=False,use_route=False)
    # e345/e286 expects indices into the ORIGINAL pool, never the restricted list.
    if chosen['sql']!=before['sql']:
     for group,indices in details.get('groups',{}).items():
      if any(t['cands'][k]['slot']==chosen['slot'] and t['cands'][k]['sql']==chosen['sql'] for k in indices):details['win']=group;break
    self.events.append(dict(index=i,did=t['did'],tid=t['tid'],db=t['db'],q=t['q'],kind=kind,before=before['sql'],after=chosen['sql'],reference=p['sql'],matching_slots=[c['slot'] for c in t['cands'] if c['sql'] in matches],proof=p['proof']))
  if resolve is not None:chosen=resolve(t,chosen)
  self.ledger[key]=T.contract(chosen['sql'],t['db'],t['q'])
  if info is not None:info.update(details)
  return chosen
