import itertools,json,re,sqlite3,sys
from collections import Counter
from functools import lru_cache
from pathlib import Path
HERE=Path(__file__).resolve().parent
OLD=next(HERE.parent.glob('e513_*'))
sys.path.insert(0,str(OLD))
from run513 import execute,grade,select
from views513 import bind
from build513 import DOMAINS
domains={x[0]:x for x in DOMAINS}
def read(p):return json.loads(p.read_text())
def run_sql(con,s):
    if not re.match(r'^\s*(select|with)\b',s,re.I):return None
    try:
        cur=con.execute(s);return sorted(cur.fetchall(),key=repr)
    except sqlite3.Error:return None
def anchor_position(d):
    turns=d['turns']
    name=re.search(r'Back to the ([^:]+):',turns[-1]['q'],re.I)[1].lower()
    return next(i for i,t in reversed(list(enumerate(turns[:-1]))) if ('for the '+name+',') in t['q'].lower())

def fixture(d):
    db,p,_,k,c,_,v,region,*_=domains[d['db']]
    the_list=d['turns'][anchor_position(d)]['q'];q=d['turns'][-1]['q']
    area=re.search(r'in the (\w+) '+region,the_list,re.I)[1]
    year=int(re.search(r'\b20\d{2}\b',the_list)[0]);other='Other'
    con=sqlite3.connect(':memory:');con.executescript(d['ddl'])
    con.executemany(f'INSERT INTO {p} VALUES(?,?,?)',[(i,'member'+str(i),area if i!=3 else other) for i in range(1,5)])
    # Two qualifying rows, one qualifying row, an otherwise qualifying outsider, and a zero-history member.
    facts=[(1,year,4),(1,year,10),(2,year,4),(3,year,4),(3,year,10),(4,1999,11),(1,2024,5),(1,2024,7),(2,2024,4)]
    con.executemany(f'INSERT INTO {c} VALUES(NULL,?,?,?)',facts)
    if 'at least two' in the_list:expected=[(1,)]
    elif 'no '+c in the_list and 'more than 8' in the_list:expected=[(2,),(4,)]
    else:raise ValueError(the_list)
    if 'total ' in q: checks=[([],[]),([1],[('member1',12)]),([4],[('member4',0)])]
    elif 'names of members' in q: checks=[([],[]),([1],[('member1',)]),([4],[])]
    elif 'how many members' in q: checks=[([],[(0,)]),([1],[(0,)]),([4],[(1,)])]
    elif 'including zero counts' in q: checks=[([],[]),([1],[(1,2)]),([4],[(4,0)])]
    else:raise ValueError(q)
    return con,expected,checks
def evaluate(views,docs,baseline):
    out=[]
    for v in views:
        f,c=v['family'],v['condition'];d=docs[f,c];db=d['db'];p=anchor_position(d);q=d['turns'][-1]['q']
        tab=re.search('Back to the ([^:]+):',q)[1].replace(' ','_');key=domains[db][3]
        con,expected,checks=fixture(d)
        anchor=baseline[f,c,p]['sqls'];body=v['body']
        a=[run_sql(con,s)==expected for s in anchor]
        assert run_sql(con,d['turns'][p]['gold'])==expected
        con.execute(f'CREATE TEMP TABLE {tab}({key} INTEGER)')
        b=[True]*7
        for ids,want in checks:
            con.execute(f'DELETE FROM {tab}');con.executemany(f'INSERT INTO {tab} VALUES(?)',[(x,) for x in ids])
            gold_body=d['turns'][-1]['gold'].replace(d['turns'][p]['gold'],f'SELECT {key} FROM {tab}')
            assert run_sql(con,gold_body)==want, (f,ids)
            b=[ok and run_sql(con,s)==want for ok,s in zip(b,body)]
        con.close()
        valid=[k for k in range(7) if a[k] and (x:=execute(db,0,anchor[k])) is not None and x[0]==1]
        donor=valid[select(db,[anchor[k] for k in valid])] if valid else None
        own=v['private']['sqls']; flags=v['private']['flags']; gold=d['turns'][-1]['gold']
        proposals={k:bind(body[k],tab,key,anchor[donor]) for k in range(7) if b[k] and not a[k] and donor is not None}
        for mode in ('own','checked','replace','unique','append'):
            pool=list(own);ballots={k:k for k in range(7) if a[k] and b[k]}
            for k,s in proposals.items():
                if mode in ('own','checked') or execute(db,0,s) is None:continue
                if mode=='unique' and pool.count(pool[k])<=1:continue
                if mode=='append':
                    if s not in pool:pool.append(s)
                    ballots[k]=pool.index(s)
                else:pool[k]=s;ballots[k]=k
            votes=list(ballots.values()) if ballots and mode!='own' else list(range(7))
            i=select(db,[pool[k] for k in votes]);rep=votes[i] if i is not None else None
            ys=[grade(db,s,gold) for s in pool]
            if mode=='own':assert flags==ys and (rep is not None and ys[rep])==v['private']['y']
            if mode in ('unique','append'):assert set(own)<=set(pool)
            corrected=[ys[ballots[k]] if k in ballots else ys[k] for k in range(7)]
            out.append(dict(family=f,condition=c,mode=mode,y=rep is not None and ys[rep],covered=any(ys),extra=len(pool)-7,original_unique=len(set(own)),lost_unique=len(set(own)-set(pool)),wins=sum(x and not y for x,y in zip(corrected,flags)),losses=sum(y and not x for x,y in zip(corrected,flags)),eligible=len(ballots),admitted_cover=any(ys[k] for k in votes),original_admitted=sum(own[k] in [pool[j] for j in votes] for k in range(7)),anchor_pass=a,body_pass=b,donor=donor))
    return out
if __name__=='__main__':
    docs={(d['family'],d['condition']):d for d in read(OLD/'dialogues.json')}
    base={(r['family'],r['condition'],r['turn']-1):r for r in read(OLD/'predictions.json') if r['arm']=='base'}
    (HERE/'long.json').write_text(json.dumps(evaluate(read(OLD/'views.json'),docs,base)))
