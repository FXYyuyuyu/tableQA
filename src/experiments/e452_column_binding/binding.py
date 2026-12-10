from collections import Counter
from contextlib import closing
import json,re,sqlite3,sys
from pathlib import Path
from sqlglot import exp,errors
from sqlglot.optimizer.scope import traverse_scope
HERE=Path(__file__).resolve().parent
EXPS=HERE.parent
sys.path.insert(0,str(EXPS/'e449_mechanical_repair'))
from repair import tree,check,extract_sql_block,read

def bind(sql,error,cols,con):
    m=re.fullmatch(r'no such column: ([\w]+)\.([\w]+)',error,re.I)
    ast=tree(sql)
    if not m or ast is None:return None
    qualifier,field=map(str.lower,m.groups())
    changed=[]
    try:
        scopes=traverse_scope(ast)
        for scope in scopes:
            sel=scope.expression
            if not isinstance(sel,exp.Select):continue
            hits=[c for c in sel.find_all(exp.Column) if c.find_ancestor(exp.Select) is sel and c.table.lower()==qualifier and c.name.lower()==field]
            if not hits:continue
            sources={a.lower():s for a,(_,s) in scope.selected_sources.items()}
            if any(not isinstance(s,exp.Table) or s.name.lower() not in cols for s in sources.values()):return None
            if qualifier in sources:
                if field in cols[sources[qualifier].name.lower()]:continue
                matches=[a for a,s in sources.items() if field in cols[s.name.lower()]]
                why='other_joined_table'
            else:
                matches=[a for a,s in sources.items() if s.name.lower()==qualifier and field in cols[qualifier]]
                if scope.parent:return None
                why='declared_alias'
            if len(matches)!=1:return None
            for c in hits:c.set('table',exp.to_identifier(matches[0],quoted=True))
            changed.append(why)
    except errors.SqlglotError:return None
    out=ast.sql(dialect='sqlite')
    if not changed or check(con,out):return None
    return out,sorted(set(changed))

def main():
    for ds in ('sparc','cosql'):
        schemas={m['db_id']:{n.lower():{c.lower() for k,c in m['column_names_original'] if k==i} for i,n in enumerate(m['table_names_original'])} for m in read(HERE.parents[2]/'data'/ds/'tables.json')}
        changes=[]
        for d in map(json.loads,(EXPS/'e392_history_factorial'/f'dialogs_{ds}.jsonl').open()):
            db=d['db'];path=HERE.parents[2]/'data'/ds/'database'/db/(db+'.sqlite')
            with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)) as con:
                for j,t in enumerate(d['turns']):
                    for k,c in enumerate(t['arms']['independent']['chains']):
                        if c['pred_sql']:continue
                        sql=extract_sql_block(re.sub(r'(?is)^.*</think>','',c['response']))
                        if sql and (fix:=bind(sql,check(con,sql),schemas[db],con)):
                            changes.append(dict(did=d['did'],tid=j,slot=k,db=db,before='',after=fix[0],reason=fix[1],failed=sql,q=c['question']))
        (HERE/f'candidates_{ds}.json').write_text(json.dumps(dict(changes=changes)))
        print(ds,len(changes),flush=True)
if __name__=='__main__':main()
