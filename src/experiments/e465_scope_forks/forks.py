from collections import defaultdict, Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
import json,re,sqlite3,sys
from sqlglot import parse_one,exp,errors
H=Path(__file__).resolve().parent;E=H.parent
sys.path.insert(0,str(E/'e466_candidate_design'))
from generate_design import g,infer,prompter
EXCLUDE={'game_1','program_share','loan_1','music_2','gymnast'}
def ident(c):return '"'+c.replace('"','""')+'"'
def simple(turn):
    d=turn.get('sql') or {}
    if any(d.get(k) for k in ('groupBy','having','orderBy','limit','union','intersect','except')):return None
    tables=d.get('from',{}).get('table_units',[])
    if len(tables)!=1 or tables[0][0]!='table_unit':return None
    try:q=parse_one(turn['query'],read='sqlite')
    except errors.SqlglotError:return None
    if not isinstance(q,exp.Select) or not q.args.get('from_') or not isinstance(q.args['from_'].this,exp.Table) or any(q.find(k) for k in (exp.AggFunc,exp.Subquery,exp.Or,exp.Window,exp.With)):return None
    return q
def witness(con,q,predicate=None):
    x=q.copy();x.set('expressions',[exp.Literal.number(1)]);x.set('distinct',None)
    if predicate is not None:x=x.where(predicate)
    return bool(con.execute(x.limit(1).sql(dialect='sqlite')).fetchone())
def prepare(ds):
    released=g.read(g.ROOT/'data'/ds/'train.json')
    ids=[i for i,d in enumerate(released) if d['interaction']]
    skip={ids[n] for n in g.read(E/g.MIRRORS[ds])}
    meta={m['db_id']:m for m in g.read(g.ROOT/'data'/ds/'tables.json')}
    anchors=[];natural=[]
    for i,d in enumerate(released):
        db=d['database_id'];t=d['interaction']
        if i in skip or db in EXCLUDE or len(t)<2:continue
        a,b=t[:2];first=simple(a)
        if first is None:continue
        filters=a['sql']['where']
        if len(filters)!=1:continue
        neg,op,col,value,second=filters[0]
        if neg or op!=2 or col[0]!=0 or not isinstance(value,(str,int,float)) or second is not None or not isinstance(first.args.get('where',None).this if first.args.get('where') else None,exp.EQ):continue
        idx=col[1][1];tab,field=meta[db]['column_names_original'][idx]
        if tab<0:continue
        table=meta[db]['table_names_original'][tab]
        val=value.strip('"\'') if isinstance(value,str) else value
        file=g.ROOT/'data'/ds/'database'/db/(db+'.sqlite')
        with closing(sqlite3.connect(file.resolve().as_uri()+'?mode=ro',uri=True)) as con:
            try:
                if not witness(con,first) or not con.execute(f'SELECT 1 FROM {ident(table)} WHERE {ident(field)} IS NOT ? LIMIT 1',(val,)).fetchone():continue
                output=[c for n,c in meta[db]['column_names_original'] if n==tab and c.lower()!=field.lower()]
                if not output:continue
                attr=min(output,key=lambda c:g.digest(['attr',db,i,c]))
                name=meta[db]['table_names'][tab]
                anchor=dict(did=i,db=db,qs=[a['utterance']],first=a['query'],field=attr,table=table,entity=name)
                anchors.append(anchor)
                cur=simple(b)
                if cur is None or b['sql']['from']['table_units']!=a['sql']['from']['table_units'] or not witness(con,cur):continue
                eq=first.args['where'].this.copy();col_nodes=list(eq.find_all(exp.Column));old=next((n for n in col_nodes if n.name.lower()==field.lower()),None)
                if old is None:continue
                old.set('table',exp.to_identifier(cur.args['from_'].this.alias_or_name))
                conds=b['sql']['where']
                if filters[0] in conds and 'or' not in conds:label='KEEP'
                elif filters[0] not in conds and witness(con,cur,exp.Not(this=exp.Paren(this=eq))):label='RESET'
                else:continue
            except (sqlite3.Error,ValueError):continue
        natural.append(dict(anchor,qs=[a['utterance'],b['utterance']],gold=b['query'],target=label))
    rank=lambda r:g.digest(['e465',ds,r['did']])
    def norm(s):return ' '.join(re.findall(r'\w+|[^\w\s]',s.casefold()))
    groups=defaultdict(lambda:defaultdict(list))
    for r in natural:groups[r['db'],norm(r['qs'][0]),norm(r['first'])][r['target']].append(r)
    out=[];used=set();n=0
    for block,labels in sorted(groups.items()):
        if len(labels)!=2:continue
        a=min(labels['KEEP'],key=rank); others=[r for r in labels['RESET'] if norm(r['qs'][1])!=norm(a['qs'][1])]
        if not others:continue
        b=min(others,key=rank)
        for row in (a,b):out.append(dict(row,section='natural_pair',pair=n));used.add(row['did'])
        n+=1
    per=Counter();tot=Counter()
    for r in sorted(natural,key=rank):
        k=r['target']; db=r['db']
        if r['did'] not in used and per[db,k]<2 and tot[k]<80:
            out.append(dict(r,section='natural_single',pair=None));per[db,k]+=1;tot[k]+=1
    seen=set();sym=0
    for r in sorted(anchors,key=rank):
        if r['db'] in seen:continue
        seen.add(r['db']);a=r['field'].replace('_',' ');name=r['entity'].replace('_',' ')
        for label,q in [('KEEP',f'What is the {a} for those {name} records?'),('RESET',f'What is the {a} for all {name} records in the database?')]:
            gold=parse_one(r['first'],read='sqlite');gold.set('expressions',[exp.column(r['field'],quoted=True)]);gold.set('distinct',None)
            if label=='RESET':gold.set('where',None)
            out.append(dict(r,qs=r['qs']+[q],section='controlled',pair=sym,target=label,gold=gold.sql(dialect='sqlite')))
        sym+=1
        if sym==30:break
    return out
if __name__=='__main__':
    (H/'requests').mkdir(exist_ok=True)
    for ds in ('sparc','cosql'):
        panel=prepare(ds);g.write(H/f'panel_{ds}.json',panel)
        p=prompter(ds);ddls={db:p._pm.get_db_prompt(p._args,db) for db in {r['db'] for r in panel}}
        def run(r):
            return dict(r,arms={a:infer(ds,r['db'],r['qs'],ddls[r['db']],a,r['did'],H) for a in ('scope','direct')})
        with ThreadPoolExecutor(22) as ex:rows=list(ex.map(run,panel))
        g.write(H/f'pred_{ds}.json',rows)
