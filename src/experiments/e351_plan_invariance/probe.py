"""Inference-only relational determinacy probes. No gold/labels are accepted."""
import hashlib,json,re,sqlite3,sys,time
from collections import Counter,defaultdict
from pathlib import Path
import sqlglot
from sqlglot import exp
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT),str(ROOT/'src/experiments/e278_train_testsuite')]
from eval.exec_eval import postprocess,remove_distinct

def normalize(s):return remove_distinct(postprocess(s)) if s else s

def intent_allows_choice(history):
    text=' '.join(history).lower();text=re.sub(r'\bfirst\s+names?\b','given_name',text)
    if re.search(r'\b(any|some|example|sample|random|first|top|few)\b',text):return True
    number=r'(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten)'
    return bool(re.search(r'\b(?:show|list|give|return|find|provide)(?:\s+(?:me|us|the|only|a)){0,2}\s+'+number+r'\s+\w',text))

def syntax(sql,history):
    if intent_allows_choice(history):return None
    try:t=sqlglot.parse_one(sql or '',read='sqlite')
    except sqlglot.errors.SqlglotError:return None
    if not isinstance(t,exp.Select):return None
    kinds=[]
    if t.args.get('limit') and not t.args.get('order'):kinds.append('unordered_limit')
    group=t.args.get('group')
    if group:
        grouped={c.sql().lower() for g in group.expressions for c in g.find_all(exp.Column)}
        for p in t.expressions:
            for c in p.find_all(exp.Column):
                if c.find_ancestor(exp.AggFunc) is not None:continue
                if c.sql().lower() not in grouped:kinds.append('bare_group_projection');break
            if 'bare_group_projection' in kinds:break
    if not kinds:return None
    tables={x.name for x in t.find_all(exp.Table)}
    cols=[]
    if group:
        cols=[c.name for g in group.expressions for c in g.find_all(exp.Column)]
    cols+=sorted({c.name for c in t.find_all(exp.Column)}-set(cols))
    return dict(kinds=kinds,tables=sorted(tables),index_columns=cols)

def query(con,sql):
    start=time.monotonic();con.set_progress_handler(lambda:int(time.monotonic()-start>3),10000)
    rows=con.execute(sql).fetchmany(20001)
    if len(rows)>20000:raise OverflowError('probe result cap')
    # Type, cell position and multiplicity preserved; row order ignored.
    return tuple(sorted(tuple(repr(v) for v in r) for r in rows))

def digest(v):return hashlib.sha256(repr(v).encode()).hexdigest()

def indices(con,spec,desc):
    names=[]
    for k,tab in enumerate(spec['tables']):
        tt=tab.replace('"','""');fields={r[1].lower():r[1] for r in con.execute(f'PRAGMA table_info("{tt}")')}
        cols=[fields[c.lower()] for c in spec['index_columns'] if c.lower() in fields]
        if not cols:continue
        name=f'e351_probe_{k}';con.execute(f'DROP INDEX IF EXISTS "{name}"')
        cs=','.join('"'+c.replace('"','""')+'" '+('DESC' if desc else 'ASC') for c in cols)
        con.execute(f'CREATE INDEX "{name}" ON "{tt}" ({cs})');names.append(name)
    return names

def witness(con,sql,spec):
    q=[sql,normalize(sql)];variants=[[],[]];plans=[]
    con.execute('PRAGMA reverse_unordered_selects=OFF')
    for i,s in enumerate(q):variants[i].append(query(con,s))
    plans.append([str(r) for r in con.execute('EXPLAIN QUERY PLAN '+q[0])])
    con.execute('PRAGMA reverse_unordered_selects=ON')
    for i,s in enumerate(q):variants[i].append(query(con,s))
    con.execute('PRAGMA reverse_unordered_selects=OFF')
    made=[]
    try:
        for desc in [False,True]:
            made=indices(con,spec,desc)
            for i,s in enumerate(q):variants[i].append(query(con,s))
            plans.append([str(r) for r in con.execute('EXPLAIN QUERY PLAN '+q[0])])
            for name in made:con.execute(f'DROP INDEX "{name}"')
            made=[]
    finally:
        for name in made:con.execute(f'DROP INDEX IF EXISTS "{name}"')
    if all(len(set(v))>1 for v in variants):
        return dict(raw_signatures=[digest(v) for v in variants[0]],normalized_signatures=[digest(v) for v in variants[1]],
                    raw_row_counts=list(map(len,variants[0])),normalized_row_counts=list(map(len,variants[1])),
                    raw_samples=[list(v[:3]) for v in variants[0]],plans=plans)
    return None

def run(item):
    import gen as G
    import signal
    def alarm(*_):raise TimeoutError('90s probe budget')
    signal.signal(signal.SIGALRM,alarm);signal.alarm(90)
    try:
        candidates=item['candidates'];lits=G.sql_literals([c['sql'] for c in candidates]);found=defaultdict(list);errors=Counter()
        for k in range(8):
            seed=f'e351-{item["dataset"]}-{item["index"]}-{k}';con=G.build(item['db'],lits,seed)
            try:
                for c in candidates:
                    if not c['syntax']:continue
                    try:w=witness(con,c['sql'],c['syntax'])
                    except (sqlite3.Error,OverflowError) as exc:errors[type(exc).__name__]+=1;continue
                    if w:found[c['slot']].append(dict(seed=seed,**w))
            finally:con.close()
        flags={str(slot):ws for slot,ws in found.items() if len(ws)>=2}
        return dict(dataset=item['dataset'],index=item['index'],did=item['did'],tid=item['tid'],db=item['db'],flags=flags,probe_abstentions=dict(errors))
    except Exception as exc:return dict(dataset=item['dataset'],index=item['index'],did=item['did'],tid=item['tid'],db=item['db'],flags={},unknown=repr(exc))
    finally:signal.alarm(0)
