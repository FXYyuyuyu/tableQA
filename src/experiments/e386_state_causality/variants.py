import copy,json,sys
from collections import Counter,defaultdict
from functools import lru_cache
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'e385_grounded_state'))
from grounding import render
from mtsql.schema.scoped_values import _connection,_schema,_ident

@lru_cache(maxsize=512)
def relations(path,stamp):
 c=_connection(path);out=[]
 try:
  for _,(table,cols) in _schema(path,stamp).items():
   groups=defaultdict(list)
   for row in c.execute('PRAGMA foreign_key_list('+_ident(table)+')'):groups[row[0]].append(row)
   for rows in groups.values():
    rows=sorted(rows,key=lambda r:r[1])
    if any(not r[3] or not r[4] for r in rows) or len({r[2].lower() for r in rows})!=1:continue
    out.append(dict(source_table=table.lower(),target_table=rows[0][2].lower(),column_pairs=[[r[3].lower(),r[4].lower()] for r in rows]))
  # Duplicate declarations do not create another semantic role.
  unique={json.dumps(x,sort_keys=True):x for x in out};return [unique[k] for k in sorted(unique)]
 finally:c.close()
def options(state,db_path):
 tables={name.lower() for s in state.get('scopes',[]) for name in s.get('tables',{}).values() if name!='derived/unresolved'}
 p=Path(db_path).resolve();stamp=(p.stat().st_mtime_ns,p.stat().st_size);edges=relations(str(p),stamp);counts=Counter((e['source_table'],e['target_table']) for e in edges)
 return [e for e in edges if counts[e['source_table'],e['target_table']]>1 and (e['source_table'] in tables or e['target_table'] in tables)]
def render_variant(state,mode,db_path):
 if mode=='combined_replay':return render(state)
 if mode=='wrapper':return render({})
 value=copy.deepcopy(state);value.pop('sql_sha256',None)
 if mode=='no_hash':return render(value)
 assert mode=='role_links';links=options(state,db_path)
 if not links:return render(value)
 value['schema_relation_options']=links
 value['relation_note']='These are distinct declared foreign-key constraints touching tables in the previous SQL, not required joins. Column pairs within one constraint jointly define one relationship. Different constraints between the same tables can represent different roles. Choose the relevant role from the CURRENT question; do not use every edge.'
 return render(value)
