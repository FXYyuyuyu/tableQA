"""Detect a witnessed row multiplication before aggregating a named entity measure."""
from contextlib import closing
from pathlib import Path
import json
import re
import sqlite3
import sys
import time

from sqlglot import exp, parse_one, errors

HERE = Path(__file__).resolve().parent
EXPS = HERE.parent
sys.path.insert(0, str(EXPS/'e341_grain_audit'))
from grain import words, mentioned


def proposal(sql, questions, tables, conn):
    q = questions[-1].lower()
    if not re.search(r'\b(average|mean|sum|total)\b', q) or re.search(r'\b(per|each|every)\b', q):
        return
    try:
        t = parse_one(sql,read='sqlite')
    except (errors.SqlglotError, ValueError):
        return
    if not isinstance(t,exp.Select) or len(t.expressions)!=1 or sum(1 for _ in t.find_all(exp.Select))!=1:
        return
    if any(t.args.get(k) for k in ('with_','group','having','distinct','order','limit','offset','windows')):
        return
    fn=t.expressions[0].unalias()
    if not isinstance(fn,(exp.Avg,exp.Sum)) or not isinstance(fn.this,exp.Column):
        return
    if not re.search(r'\b(average|mean)\b' if isinstance(fn,exp.Avg) else r'\b(sum|total)\b',q):
        return
    joins=t.args.get('joins',[])
    if not joins or any(not j.args.get('on') or j.args.get('side') or j.args.get('method') or (j.args.get('kind') or '').upper() not in ('','INNER') for j in joins):
        return
    sources=[t.args['from_'].this,*[j.this for j in joins]]
    if any(not isinstance(s,exp.Table) or s.name.lower() not in tables for s in sources):
        return
    col=fn.this
    owners=[s for s in sources if col.name.lower() in tables[s.name.lower()]['columns'] and
            (not col.table or s.alias_or_name.lower()==col.table.lower())]
    if len(owners)!=1:
        return
    owner=owners[0]
    if not mentioned(owner.name,' '.join(questions[-4:])) or not words(col.name)<=words(' '.join(questions[-2:])):
        return
    pk=tables[owner.name.lower()]['pk']
    if len(pk)!=1:
        return
    key=exp.column(pk[0],table=owner.alias_or_name,quoted=True)
    inner=t.copy().select(key.copy(),append=False)
    probe=inner.copy().group_by(key.copy()).having('COUNT(*) > 1').limit(1)
    if not conn.execute(probe.sql(dialect='sqlite')).fetchone():
        return
    new=t.copy()
    new.set('from_',exp.From(this=owner.copy()))
    new.set('joins',None)
    new.set('where',exp.Where(this=exp.In(this=key,query=exp.Subquery(this=inner))))
    sql_new=new.sql(dialect='sqlite')
    conn.execute('EXPLAIN QUERY PLAN '+sql_new).fetchall()
    return dict(after=sql_new,entity=owner.name,measure=col.name,witness_query=probe.sql(dialect='sqlite'))


def read_schema(conn):
    names=[r[0] for r in conn.execute("select name from sqlite_master where type='table'")]
    result={}
    for name in names:
        fields=list(conn.execute('pragma table_info("'+name.replace('"','""')+'")'))
        result[name.lower()]=dict(columns={r[1].lower() for r in fields},pk=[r[1] for r in fields if r[5]])
    return result


def generate():
    for ds in ('sparc','cosql'):
        changes=[]
        unknown=[]
        for d in map(json.loads,(EXPS/'e392_history_factorial'/f'dialogs_{ds}.jsonl').open()):
            db=d['db']
            path=HERE.parents[2]/'data'/ds/'database'/db/(db+'.sqlite')
            with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)) as conn:
                schema=read_schema(conn)
                questions=[]
                for j,t in enumerate(d['turns']):
                    cs=t['arms']['independent']['chains']
                    questions.append(cs[0]['question'])
                    for k,c in enumerate(cs):
                        sql=c['pred_sql']
                        if not sql or not re.search(r'\b(avg|sum)\s*\(',sql,re.I):
                            continue
                        deadline=time.monotonic()+4
                        conn.set_progress_handler(lambda:int(time.monotonic()>deadline),10000)
                        try:
                            info=proposal(sql,questions,schema,conn)
                        except sqlite3.Error as exc:
                            unknown.append(dict(db=db,did=d['did'],tid=j,slot=k,error=str(exc)))
                            continue
                        if info:
                            changes.append(dict(did=d['did'],tid=j,slot=k,db=db,before=sql,**info))
        (HERE/f'candidates_{ds}.json').write_text(json.dumps(dict(changes=changes,unknown=unknown)))
        print(ds,len(changes),'unknown',len(unknown),flush=True)


def score():
    sys.path.insert(0,str(EXPS/'e434_field_roles'))
    from score_experiments import comparison,prepare,trial
    trial.SETDIRS.extend(EXPS/e/'suite_extra' for e in ('e436_display_history','e437_sort_contract','e438_rowset_generation'))
    out={}
    for ds in ('sparc','cosql'):
        rows=prepare(ds,HERE,'pool')
        events=[]
        for r in rows:
            if cs:=r['info'].get('candidate_sql'):
                flags={k:[trial.labels(('train',ds,r['db'],s,r['gold']))[1]['ts'] for s in seq] for k,seq in cs.items()}
                events.append(dict(did=r['did'],tid=r['tid'],db=r['db'],q=r['q'],flags=flags))
        out[ds]=dict(all=comparison(rows,'pool','base'),outside_loan=comparison([r for r in rows if r['db']!='loan_1'],'pool','base'),events=events)
    trial.di.write(HERE/'report.json',out)


if __name__=='__main__':
    if sys.argv[1]=='select':
        sys.path.insert(0,str(EXPS/'e437_sort_contract'))
        from select_pool import main
        main(HERE)
    elif sys.argv[1]=='score':
        score()
    else:
        generate()
