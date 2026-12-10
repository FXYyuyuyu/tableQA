"""Leave-one-database-out gold transition diagnostics and deployable projection predictions."""
import json,re,sqlite3,sys,time,warnings
from collections import Counter,defaultdict
from functools import lru_cache
from pathlib import Path
import numpy as np
import sqlglot
from sqlglot import exp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion

H=Path(__file__).resolve().parent
ROOT=H.parents[2]
def read(p):return json.loads(p.read_text())
def write(p,x):p.write_text(json.dumps(x,ensure_ascii=False))
@lru_cache(None)
def ast(sql):
    try:return sqlglot.parse_one(sql,read='sqlite')
    except Exception:return None
def projection(sql):
    node=ast(sql)
    while isinstance(node,(exp.SetOperation,exp.Subquery)):node=node.this
    if not isinstance(node,exp.Select):return 'unknown'
    fields=[v.unalias() for v in node.expressions]
    if any(isinstance(v,exp.Count) for v in fields):return 'count'
    if node.args.get('distinct'):return 'distinct'
    if any(v.is_star for v in fields):return 'all'
    return 'named'
@lru_cache(None)
def conn(ds,db):
    p=ROOT/'data'/ds/'database'/db/(db+'.sqlite')
    return sqlite3.connect(f'file:{p}?mode=ro',uri=True)
@lru_cache(None)
def entity(ds,db,sql):
    n=ast(sql)
    if not isinstance(n,exp.Select) or len(list(n.find_all(exp.Select)))!=1:return None
    tables=list(n.find_all(exp.Table))
    if not tables or any(n.args.get(x) for x in ('group','having','offset')):return None
    table=tables[0].name
    c=conn(ds,db)
    deadline=time.monotonic()+1
    c.set_progress_handler(lambda:time.monotonic()>deadline,2000)
    try:
        keys=[r[1] for r in sorted(c.execute('pragma table_info("'+table.replace('"','""')+'")'),key=lambda x:x[5]) if r[5]]
        if not keys:return None
        fields=n.expressions
        projected=[x.unalias() for x in fields]
        # Joined rows can identify several entities. Require explicit exposure
        # of the first table's entire primary key; never guess one from values.
        if len(tables)>1:
            if len({t.name.lower() for t in tables})!=len(tables):return None
            pk={k.lower() for k in keys}
            idx={x.name.lower():i for i,x in enumerate(projected) if isinstance(x,exp.Column)
                 and x.table.lower()==tables[0].alias_or_name.lower() and x.name.lower() in pk}
            if set(idx)!=pk:return None
            res=c.execute(sql).fetchmany(30001)
            ids={tuple(row[idx[k.lower()]] for k in keys) for row in res}
            if not res or len(res)>30000 or any(None in key for key in ids):return None
            names={t.alias_or_name.lower():t.name.lower() for t in tables}
            def resolve(x):
                if isinstance(x,exp.Column) and x.table.lower() in names:
                    return exp.column(x.name.lower(),table=names[x.table.lower()])
                return x
            return table.lower(),ids,tuple(x.transform(resolve).sql().lower() for x in projected),False
        if n.args.get('distinct'):return None
        aggs=list(n.find_all(exp.AggFunc))
        if aggs and not (len(n.expressions)==1 and len(aggs)==1 and isinstance(n.expressions[0].unalias(),(exp.Count,exp.Sum,exp.Avg,exp.Min,exp.Max))):return None
        if n.args.get('limit') and not n.args.get('order'):return None
        # Skip positional/alias ordering, which may change when projecting identity.
        if n.args.get('order') and (list(n.args['order'].find_all(exp.Literal)) or any(x.alias for x in n.expressions)):return None
        q=n.copy()
        q.set('expressions',[exp.column(k,quoted=True) for k in keys])
        records=c.execute(q.sql(dialect='sqlite')).fetchmany(30001)
        if not records or len(records)>30000 or any(None in r for r in records):return None
        if aggs:
            scalar=c.execute(sql).fetchone()
            if scalar is None or scalar[0] is None:return None
            if isinstance(aggs[0],exp.Count) and scalar[0]!=len(records):return None
        def canonical(x):
            return exp.column(x.name.lower(),table=table.lower()) if isinstance(x,exp.Column) else x
        return table.lower(),set(records),tuple(x.transform(canonical).sql().lower() for x in projected),bool(aggs)
    except (sqlite3.Error,ValueError):return None
def relation(a,b):
    if not a or not b or a[0]!=b[0] or a[3]:return 'unverified'
    if b[3] and b[1]==a[1]:return 'aggregate'
    if b[3]:return 'unverified'
    if b[1]<a[1]:return 'subset'
    if b[1].isdisjoint(a[1]):return 'disjoint'
    if b[1]==a[1] and b[2]!=a[2]:return 'same_entities_changed_projection'
    return 'other'
def terms(q):
    words=re.findall(r"[a-z]+",q.lower())
    return {' '.join(words[i:i+k]) for k in (1,2,3) for i in range(len(words)-k+1)}
def run(ds):
    rows=[]
    for d in read(ROOT/'data'/ds/'train.json'):
        db=d['database_id']
        for a,b in zip(d['interaction'],d['interaction'][1:]):
            pa,pb=a['query'],b['query']
            rows.append((db,b['utterance'],projection(pa),projection(pb),relation(entity(ds,db,pa),entity(ds,db,pb))))
    pairs=read(next(H.parent.glob('e491*/paired_'+ds+'.json')))
    mirror=[(i,r['db'],r['q'],projection(pairs[i-1]['chosen']['archive'])) for i,r in enumerate(pairs) if r['tid']]
    output={};diag=Counter();hits=Counter();triggers=Counter()
    for db in sorted(set(r[0] for r in rows)|set(r[1] for r in mirror)):
        train=[r for r in rows if r[0]!=db]; test=[r for r in rows if r[0]==db]
        held=[r for r in mirror if r[1]==db]
        vocab=defaultdict(Counter)
        for _,q,_,_,rel in train:
            for term in terms(q):vocab[term][rel]+=1
        rules={}
        for t,c in vocab.items():
            rel,n=c.most_common(1)[0]
            if rel not in ('other','unverified') and n>=10 and n/sum(c.values())>=.85:rules[t]=(n/sum(c.values()),n,t,rel)
        for _,q,_,_,rel in test:
            match=max((rules[t] for t in terms(q) if t in rules),default=None)
            if match:
                triggers[match[3]]+=1;hits[match[3]]+=rel==match[3]
        vec=FeatureUnion([('words',TfidfVectorizer(ngram_range=(1,2))),('chars',TfidfVectorizer(analyzer='char_wb',ngram_range=(3,4),min_df=2))])
        features=vec.fit_transform([r[1] for r in train])
        probes=[(r[1],r[2]) for r in test]+[(r[2],r[3]) for r in held]
        if not probes:continue
        sim=(vec.transform([q for q,_ in probes])@features.T).toarray()
        for j,(_,prev) in enumerate(probes):
            scores=sim[j]+.2*np.array([r[2]==prev for r in train])
            ids=np.argsort(-scores,kind='stable')[:5];label,count=Counter(train[k][3] for k in ids).most_common(1)[0]
            if j<len(test):
                diag['baseline']+=int(prev==test[j][3]);diag['retrieval']+=int(label==test[j][3])
            else:output[held[j-len(test)][0]]=[label,count]
    cue_counts={}
    patterns={'of_these':r'\bof (?:these|those|them)\b','among':r'\bamong (?:these|those|them)\b','excluding':r'\b(?:excluding|except|other than)\b','how_many_of':r'\bhow many of (?:those|these|them)\b'}
    for cue,pattern in patterns.items():
        cue_counts[cue]=Counter(r[4] for r in rows if re.search(pattern,r[1],re.I))
    result=dict(cues=cue_counts,n=len(rows),labels=Counter(r[4] for r in rows),relation_trigger=triggers,relation_correct=hits,projection=diag)
    write(H/f'diagnostic_{ds}.json',result);write(H/f'pred_{ds}.json',output)
if __name__=='__main__':run(sys.argv[1])
