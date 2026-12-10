"""Verify that retrieved-example relevance cites actual target schema fields."""
import re,sqlite3
from functools import lru_cache
from pathlib import Path
R=Path(__file__).resolve().parents[3]
@lru_cache(maxsize=500)
def catalogue(db):
 con=sqlite3.connect(f'file:{R}/data/sparc/database/{db}/{db}.sqlite?mode=ro',uri=True)
 try:
  result={}
  for (table,) in con.execute("SELECT name FROM sqlite_master WHERE type='table'"):
   quoted='"'+table.replace('"','""')+'"';result[table.lower()]={c[1].lower() for c in con.execute('PRAGMA table_info('+quoted+')')}
  return result
 finally:con.close()
def schema_grounded(label,db):
 if label.get('error') or not label.get('quotes_verified'):return False
 value=label['review'];evidence=value.get('target_schema_evidence',[])
 if not evidence:return value.get('target_family') in ['scope','negation']
 cat=catalogue(db)
 for text in evidence:
  refs=re.findall(r'([A-Za-z_][A-Za-z_0-9]*)\.([A-Za-z_][A-Za-z_0-9]*)',text)
  if not refs or any(table.lower() not in cat or col.lower() not in cat[table.lower()] for table,col in refs):return False
 return True
