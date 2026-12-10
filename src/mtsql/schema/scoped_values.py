"""Case repair grounded in a uniquely resolved predicate column, never another column."""
from functools import lru_cache
from pathlib import Path
import sqlite3,time
import sqlglot
from sqlglot import exp
from sqlglot.optimizer.scope import traverse_scope

def _ident(x):return '"'+x.replace('"','""')+'"'
def _connection(path):
 c=sqlite3.connect(Path(path).resolve().as_uri()+'?mode=ro',uri=True,timeout=2)
 c.text_factory=lambda b:b.decode('utf-8',errors='replace');start=time.monotonic()
 c.set_progress_handler(lambda:int(time.monotonic()-start>2),10000)
 return c
@lru_cache(maxsize=512)
def _schema(path,stamp):
 c=_connection(path)
 try:
  tables=[r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type IN ('table','view')")]
  return {t.lower():(t,{r[1].lower():r[1] for r in c.execute('PRAGMA table_info('+_ident(t)+')')}) for t in tables}
 finally:c.close()
@lru_cache(maxsize=100000)
def _lookup(path,stamp,table,column,value):
 c=_connection(path);col=_ident(column);tab=_ident(table)
 try:
  if c.execute(f'SELECT 1 FROM {tab} WHERE {col} COLLATE BINARY = ? AND typeof({col}) = \'text\' LIMIT 1',(value,)).fetchone():return value,'exact'
  rows=c.execute(f'SELECT DISTINCT {col} COLLATE BINARY FROM {tab} WHERE lower({col}) = lower(?) AND typeof({col}) = \'text\' LIMIT 2',(value,)).fetchall()
  if len(rows)==1:return rows[0][0],'unique_case_match'
  return value,'ambiguous' if rows else 'not_found'
 finally:c.close()

def snap_with_evidence(sql,db_path):
 if not sql:return sql,[]
 path=str(Path(db_path).resolve());p=Path(path)
 if not p.is_file():raise FileNotFoundError(path)
 stamp=(p.stat().st_mtime_ns,p.stat().st_size)
 try:
  parsed=sqlglot.parse(sql,read='sqlite')
  if len(parsed)!=1 or not isinstance(parsed[0],(exp.Select,exp.Union,exp.Intersect,exp.Except)):return sql,[]
  scopes=list(traverse_scope(parsed[0]))
 except sqlglot.errors.SqlglotError:return sql,[]
 schema=_schema(path,stamp);patches={};proofs=[]
 for scope in scopes:
  if not isinstance(scope.expression,exp.Select):continue
  try:sources={k.lower():v[1] for k,v in scope.selected_sources.items()}
  except sqlglot.errors.OptimizeError:continue
  def bind(col):
   if not isinstance(col,exp.Column) or col.is_star:return None
   # Derived tables/CTEs and unresolved/correlated references abstain.
   if col.table:
    source=sources.get(col.table.lower())
    if not isinstance(source,exp.Table) or source.db or source.catalog:return None
    name=source.name.lower()
    if name in schema and col.name.lower() in schema[name][1]:return schema[name][0],schema[name][1][col.name.lower()]
    return None
   if any(not isinstance(s,exp.Table) or s.db or s.catalog for s in sources.values()):return None
   owners=[]
   for source in sources.values():
    name=source.name.lower()
    if name in schema and col.name.lower() in schema[name][1]:owners.append((schema[name][0],schema[name][1][col.name.lower()]))
   return owners[0] if len(owners)==1 else None
  pairs=[]
  for node in scope.expression.find_all(exp.EQ,exp.NEQ,exp.In):
   if node.find_ancestor(exp.Select) is not scope.expression:continue
   if isinstance(node,exp.In):
    if node.args.get('query'):continue
    pairs.extend((node.this,x) for x in node.expressions)
   else:pairs.extend([(node.this,node.expression),(node.expression,node.this)])
  for col,lit in pairs:
   if not isinstance(lit,exp.Literal) or not lit.is_string:continue
   target=bind(col)
   if target is None:continue
   start,end=lit.meta.get('start'),lit.meta.get('end')
   if start is None or end is None or sql[start:start+1]!="'":continue
   new,reason=_lookup(path,stamp,*target,lit.this)
   if new==lit.this:continue
   patch="'"+new.replace("'","''")+"'"
   if (start,end) in patches and patches[start,end]!=patch:return sql,[]
   patches[start,end]=patch;proofs.append(dict(table=target[0],column=target[1],before=lit.this,after=new,reason=reason,start=start,end=end))
 out=sql
 for (start,end),value in sorted(patches.items(),reverse=True):out=out[:start]+value+out[end+1:]
 return out,proofs

def snap_literals_scoped(sql,db_path):return snap_with_evidence(sql,db_path)[0]
