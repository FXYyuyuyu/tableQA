"""Repair a failed unambiguous field binding or an explicitly requested missing grouping."""
from collections import Counter
from contextlib import closing
from difflib import SequenceMatcher
import json
from pathlib import Path
import re,sqlite3,sys
from sqlglot import exp,parse,errors
from mtsql.gen.parser import extract_sql_block
from mtsql.gen.sql_guard import clean_sql

HERE=Path(__file__).resolve().parent
EXPS=HERE.parent
ROOT=HERE.parents[2]
EACH=re.compile(r'\b(?:each|per|for every|group(?:ed)? by|broken down by)\b',re.I)
def read(path):return json.loads(path.read_text())

def tree(sql):
    try: xs=parse(sql,read='sqlite')
    except (errors.SqlglotError,ValueError):return None
    return xs[0] if len(xs)==1 and isinstance(xs[0],exp.Select) else None

def check(con,sql):
    try:con.execute('EXPLAIN QUERY PLAN '+sql).fetchall()
    except (sqlite3.Error,sqlite3.Warning) as e:return str(e)
    return ''

def spelling(sql,con,cols,error):
    m=re.fullmatch(r'no such column: ([\w.]+)',error,re.I)
    t=tree(sql)
    if not m or t is None or len(list(t.find_all(exp.Select)))!=1:return None
    target=m[1].split('.')[-1].lower()
    if any(target in cs for cs in cols.values()):return None
    src=[t.args['from_'].this] if t.args.get('from_') else []
    src.extend(j.this for j in t.args.get('joins',[]))
    if not src or any(not isinstance(a,exp.Table) or a.name.lower() not in cols for a in src):return None
    names={a.alias_or_name.lower():a.name.lower() for a in src}
    tokens=[c for c in t.find_all(exp.Column) if c.name.casefold()==target]
    if not tokens:return None
    bound=set()
    for c in tokens:
        if c.table: tname=names.get(c.table.lower())
        else:tname=next(iter(names.values())) if len(names)==1 else None
        if not tname:return None
        bound.add(tname)
    if len(bound)!=1:return None
    candidates=sorted(((SequenceMatcher(None,target,col).ratio(),col) for col in cols[bound.pop()]),reverse=True)
    if not candidates or candidates[0][0]<.85 or len(candidates)>1 and candidates[0][0]-candidates[1][0]<.10:return None
    for c in tokens:c.set('this',exp.to_identifier(candidates[0][1],quoted=True))
    out=t.sql(dialect='sqlite')
    return out if not check(con,out) else None

def grouping(sql,q,con,require_cue=True):
    if require_cue and not EACH.search(q):return None
    t=tree(sql)
    if t is None or t.args.get('group') or t.args.get('distinct') or t.find(exp.Window) or len(list(t.find_all(exp.Select)))!=1:return None
    outputs=[p.unalias() for p in t.expressions]
    fields=[p for p in outputs if isinstance(p,exp.Column) and not p.is_star]
    if not fields or not any(isinstance(p,exp.AggFunc) for p in outputs) or not all(p in fields or isinstance(p,exp.AggFunc) for p in outputs):return None
    out=t.group_by(*[p.copy() for p in fields]).sql(dialect='sqlite')
    return out if not check(con,out) else None

def main():
    for a in ('typo','group','combined'):(HERE/a).mkdir(exist_ok=True)
    for ds in ('sparc','cosql'):
        metas=read(ROOT/'data'/ds/'tables.json')
        schemas={m['db_id']:{n.lower():{c.lower() for k,c in m['column_names_original'] if k==i} for i,n in enumerate(m['table_names_original'])} for m in metas}
        edits={a:[] for a in ('typo','group','combined')};counts=Counter()
        for g in map(json.loads,(EXPS/'e392_history_factorial'/f'dialogs_{ds}.jsonl').open()):
            db=g['db'];path=ROOT/'data'/ds/'database'/db/(db+'.sqlite')
            with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)) as con:
                for j,t in enumerate(g['turns']):
                    for k,c in enumerate(t['arms']['independent']['chains']):
                        q=c['question'];raw=c['pred_sql'];counts['slots']+=1
                        # Recover only an actual failed identifier from a discarded SQL, never an arbitrary second answer.
                        attempted=raw or extract_sql_block(re.sub(r'(?is)^.*</think>','',c['response']))
                        if not raw:counts['empty_archived']+=1
                        if not attempted:continue
                        error=check(con,attempted);fix=None
                        if error:
                            counts['compile_error']+=1
                            if error.startswith('no such column:'):counts['missing_column']+=1
                            fix=spelling(attempted,con,schemas[db],error)
                        group=grouping(raw,q,con) if raw and not error else None
                        combo=(grouping(fix,q,con) or fix) if fix else group
                        for a,new in [('typo',fix),('group',group),('combined',combo)]:
                            if new and new!=raw:
                                edits[a].append(dict(did=g['did'],tid=j,db=db,slot=k,question=q,before=raw,failed_sql=attempted,after=new))
        for a,changes in edits.items():
            (HERE/a/f'candidates_{ds}.json').write_text(json.dumps(dict(changes=changes)))
        (HERE/f'census_{ds}.json').write_text(json.dumps(counts))
        print(ds,counts,{a:len(x) for a,x in edits.items()},flush=True)
if __name__=='__main__':main()
