"""Measure new question-grounded conditions and their power to distinguish prior result sets."""
import json,re,sys,sqlite3,time
from functools import lru_cache
from collections import Counter,defaultdict
from pathlib import Path
import sqlglot
from sqlglot import exp
H=Path(__file__).resolve().parent;X=H.parent;ROOT=H.parents[2]
sys.path.insert(0,str(next(X.glob('e493_*'))))
from experiment import inputs
def dev_rows(ds):
    from confirm import dev_rows as formal_rows
    yield from formal_rows(ds)
from experiment import schema
from common479 import groups,signature
sys.path.insert(0,str(next(X.glob('e492_*'))))
from report492 import paired
sys.path.insert(0,str(next(X.glob('e268_*'))))
from value2 import domains
def read(p):return json.loads(p.read_text())
def write(p,obj):p.write_text(json.dumps(obj,ensure_ascii=False,indent=1))
def dbpath(ds,db):return ROOT/'data'/ds/'database'/db/(db+'.sqlite')
def quote(s):return '"'+s.replace('"','""')+'"'
@lru_cache(None)
def index(ds,db):
    rev=defaultdict(list)
    for (t,c),values in domains(str(dbpath(ds,db))).items():
        for norm,v in values.items():
            if 2<=len(norm)<=75:rev[norm].append((t,c,v))
    return rev
SKIP=set('all any the and are for how what who which that this these those their they have has his her not new there first last name number student students each both other with from can you was were yes no show list where in on is as at it of or by to be do me my us an'.split())
NEG=re.compile(r"\b(not|except|excluding|without|instead of|either|or)\b|n't",re.I)
STATES={r['name'].lower():r['code'][3:].lower() for r in read(Path('/usr/share/iso-codes/json/iso_3166-2.json'))['3166-2'] if r['code'].startswith('US-')}
def spans(q):
    w=re.findall(r"[\w]+(?:['’-][\w]+)*",q.lower())
    return {' '.join(w[i:i+n]) for i in range(len(w)) for n in range(1,min(7,len(w)-i)+1)}
def facts(ds,db,q,history):
    if NEG.search(q):return {}
    words=spans(q)-history
    rev=index(ds,db);matches={}
    for term in words:
        if term in SKIP or not re.search('[a-z]',term) or len(term)<3:continue
        vals=list(rev.get(term,()))
        if term in STATES:vals.extend(a for a in rev.get(STATES[term],()) if 'state' in a[1])
        if vals:matches[term]=set(vals)
    return {s:matches[s] for s in sorted(matches) if not any(s!=t and s in spans(t) for t in matches)}
@lru_cache(16000)
def shape(ds,db,sql):
    try:n=sqlglot.parse_one(sql,read='sqlite')
    except Exception:return
    if not isinstance(n,exp.Select) or len(list(n.find_all(exp.Select)))!=1:return
    tables={t.alias_or_name.lower():t.name.lower() for t in n.find_all(exp.Table)}
    def resolve(col):
        if not isinstance(col,exp.Column):return
        c=col.name.lower();owners=[t for alias,t in tables.items() if (not col.table or alias==col.table.lower()) and c in schema(ds,db).get(t,())]
        if len(owners)==1:return owners[0],c
    fields=[resolve(v.unalias()) for v in n.expressions]
    where=n.args.get('where')
    clauses=list(where.this.flatten()) if where and isinstance(where.this,exp.And) else [where.this] if where else []
    cond={}
    for i,node in enumerate(clauses):
        if not isinstance(node,exp.EQ):continue
        for col,val in [(node.this,node.expression),(node.expression,node.this)]:
            field=resolve(col)
            if field and isinstance(val,exp.Literal) and val.is_string:cond[(*field,val.this)]=i
    return n,fields,clauses,cond
@lru_cache(12000)
def material(ds,db,sql,f):
    sh=shape(ds,db,sql)
    if not sh or f not in sh[3]:return False
    n,_,clauses,cs=sh
    rest=[v.copy() for i,v in enumerate(clauses) if i!=cs[f]]
    q=n.copy();q.set('where',exp.Where(this=exp.and_(*rest)) if rest else None)
    a=signature(ds,db,sql);b=signature(ds,db,q.sql(dialect='sqlite'))
    return a is not None and b is not None and a!=b
@lru_cache(None)
def meta(ds,db):
    m=next(x for x in read(ROOT/'data'/ds/'tables.json') if x['db_id']==db)
    fields=[(m['table_names_original'][i].lower(),c.lower()) if i>=0 else None for i,c in m['column_names_original']]
    fk={frozenset([fields[i],fields[j]]) for i,j in m['foreign_keys']}
    keys={fields[i] for i in m['primary_keys'] if isinstance(i,int)}
    return fk,keys
@lru_cache(4000)
def matchkeys(ds,db,f,c):
    t,col,v=f
    with sqlite3.connect(dbpath(ds,db).resolve().as_uri()+'?mode=ro',uri=True) as conn:
        deadline=time.monotonic()+2
        conn.set_progress_handler(lambda:time.monotonic()>deadline,5000)
        try:rows=conn.execute(f'SELECT DISTINCT {quote(c)} FROM {quote(t)} WHERE {quote(col)}=?',(v,)).fetchmany(20001)
        except sqlite3.Error:return
    if len(rows)<=20000:return {repr(r[0]) for r in rows if r[0] is not None}
def prior_probe(ds,db,priors,f):
    views=[]
    for sql in priors:
        sh=shape(ds,db,sql);sig=signature(ds,db,sql)
        if not sh or not sig or len(sh[1])!=sig[0]:return []
        views.append([(k,{row[j] for row in sig[1] if row[j]!='None'}) for j,k in enumerate(sh[1]) if k])
    fk,pk=meta(ds,db);out=[]
    for a,sa in views[0]:
        for b,sb in views[1]:
            for anchor in (a,b) if a!=b else (a,):
                if anchor[0]!=f[0] or (a!=b and frozenset((a,b)) not in fk):continue
                # Require a unique identity on the condition's table, also allowing declared UNIQUE.
                if not unique(ds,db,anchor):continue
                match=matchkeys(ds,db,f,anchor[1])
                if match is None:continue
                aa,bb=sa&match,sb&match
                out.append(dict(key=anchor,before=[len(sa),len(sb)],after=[len(aa),len(bb)],different=aa!=bb,only_one=bool(aa)!=bool(bb)))
    return out
@lru_cache(None)
def unique(ds,db,field):
    t,c=field
    # Verify actual non-null uniqueness independently of annotation quality.
    with sqlite3.connect(dbpath(ds,db).resolve().as_uri()+'?mode=ro',uri=True) as conn:
        z=quote(c)
        return bool(conn.execute(f'SELECT count(*)>0 AND count(*)=count(DISTINCT {z}) FROM {quote(t)}').fetchone()[0])
def run(ds,split):
    rows=[];events=[];stats=Counter();modes=('question','cross','split')
    for i,(r,_) in enumerate(inputs(ds) if split=='train' else dev_rows(ds)):
        q=r['q'].rsplit('|',1)[-1];db=r['db'];sql=r['sqls']
        if not r['tid']:prev=[];seen=set()
        gs=groups(ds,db,sql);labels={a:r['base'] for a in modes};picks={}
        if prev and r['tid']:
            stats['follow']+=1
            phrases=facts(ds,db,q,seen)
            if phrases:
                stats['has_new_value']+=1
                cards=[];shapes=[shape(ds,db,s) for s in sql];bs=signature(ds,db,r['selected'])
                for phrase,fs in phrases.items():
                    for f in sorted(fs):
                        voters=[j for j,sh in enumerate(shapes) if sh and f in sh[3]]
                        pri=prior_probe(ds,db,prev,f) if len(prev)==2 else []
                        cards.append(dict(phrase=phrase,f=f,unique=len(fs)==1,voters=voters,prior=pri))
                for name,key in [('aligned',None),('different','different'),('only_one','only_one')]:
                    if any(key is None or p[key] for c in cards for p in c['prior']):stats[name]+=1
                proposed={a:set() for a in modes}
                for k,s in enumerate(sql):
                    sig=signature(ds,db,s)
                    if sig is None or sig==bs:continue
                    cluster=next(g for g in gs if k in g)
                    for c in cards:
                        f=tuple(c['f']);donor=any(j not in cluster for j in c['voters'])
                        if not (c['unique'] or donor) or not material(ds,db,s,f):continue
                        base=shape(ds,db,r['selected'])
                        if not base or f in base[3]:continue
                        if c['unique']:proposed['question'].add(k)
                        if c['unique'] or donor:proposed['cross'].add(k)
                        if donor and any(p['different'] for p in c['prior']):proposed['split'].add(k)
                for mode,ks in proposed.items():
                    if ks and len({signature(ds,db,sql[k]) for k in ks})==1:
                        k=min(ks);picks[mode]=k;labels[mode]=r['correct'][k]
                events.append(dict(i=i,did=r['did'],tid=r['tid'],q=q,db=db,prior=prev,cards=cards,picks=picks,base=r['base'],labels=labels))
        rows.append(dict(did=r['did'],base=r['base'],**labels));seen.update(spans(q))
        prev=[sql[g[0]] for g in gs[:2]]
    scores={m:paired(rows,'base',m) for m in modes};scores['cross_vs_question']=paired(rows,'question','cross')
    write(H/f'{split}_{ds}.json',dict(stats=stats,scores=scores,events=events))
if __name__=='__main__':run(*sys.argv[1:3])
