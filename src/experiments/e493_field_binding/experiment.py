"""Projection-only changes backed by a current-question field and an outside-chain witness."""
import json,re,sys
from pathlib import Path
from functools import lru_cache
from collections import Counter,defaultdict
from dataclasses import dataclass
import sqlglot
from sqlglot import exp
H=Path(__file__).resolve().parent
X=H.parent
ROOT=H.parents[2]
sys.path.insert(0,str(next(X.glob('e479_*'))))
from common479 import groups,mirror,snapshots,signature
def read(p):return json.loads(p.read_text())
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=1))
@lru_cache(None)
def schema(ds,db):
    s=next(x for x in read(ROOT/'data'/ds/'tables.json') if x['db_id']==db)
    return {t.lower():{c.lower() for k,c in s['column_names_original'] if k==i} for i,t in enumerate(s['table_names_original'])}
@lru_cache(maxsize=16000)
def parse(ds,db,sql):
    try:n=sqlglot.parse_one(sql,read='sqlite')
    except Exception:return
    if not isinstance(n,exp.Select) or len(list(n.find_all(exp.Select)))!=1:return
    if n.args.get('with_') or n.args.get('with'):return
    tables=list(n.find_all(exp.Table)); names=schema(ds,db)
    if not tables or any(t.name.lower() not in names for t in tables):return
    aliases={t.alias_or_name.lower():t.name.lower() for t in tables}
    if len(tables)!=len(set(aliases.values())):return
    # Output aliases and ordinals may change the effective grouping/ordering.
    labels={item.alias.lower() for item in n.expressions if item.alias}
    for clause in ('group','order','having'):
        expr=n.args.get(clause)
        if expr and (any(c.name.lower() in labels for c in expr.find_all(exp.Column)) or
                     any(v.is_int for v in expr.find_all(exp.Literal))):return
    def norm(node):
        if isinstance(node,exp.Table):return exp.to_table(node.name.lower())
        if isinstance(node,exp.Column):
            col=node.name.lower(); owners=[t for t in aliases.values() if col in names[t]]
            table=aliases.get(node.table.lower()) if node.table else owners[0] if len(owners)==1 else None
            if not table or col not in names[table]:raise ValueError
            return exp.column(col,table=table)
        return node
    try:
        fields=[v.unalias().transform(norm) for v in n.expressions]
        if any(any(isinstance(x,(exp.AggFunc,exp.Window,exp.Star)) for x in v.walk()) for v in fields):return
        if not all(isinstance(v,exp.Column) for v in fields):return
        n=n.copy();n.set('expressions',[exp.Star()])
        return n.transform(norm).sql(dialect='sqlite'),tuple(v.sql().lower() for v in fields)
    except (ValueError,KeyError):return

def tokens(s):
    w=re.findall('[a-z0-9]+',re.sub('([a-z])([A-Z])',r'\1 \2',s).lower())
    return {x[:-3]+'y' if x.endswith('ies') else x[:-1] if len(x)>3 and x.endswith('s') else x for x in w}
def named(field,q):
    col=field.split('.')[-1]
    words=tokens(col)
    return bool(words and words<=tokens(q))
def bindings(response,ds,db):
    # Only completed structured answer fields. Never inspect a thought or the emitted SQL.
    if '<think>' in response and '</think>' not in response:return set()
    response=response.split('</think>')[-1]
    parts=[]
    for line in response.splitlines():
        if re.match(r'^\s*SQL\s*:',line,re.I):break
        m=re.match(r'^\s*PROJECTION\s*:\s*(.*)',line,re.I)
        if m:parts.append(m[1])
        if re.match(r'^\s*OPS\s*:',line,re.I):
            parts.extend(re.findall(r'\bSELECT\(([^;]*)\)\s*<-',line,re.I))
    names=schema(ds,db)
    return {t.lower()+'.'+c.lower() for t,c in re.findall(r'\b(\w+)\.(\w+)\b',' '.join(parts)) if c.lower() in names.get(t.lower(),())}
ARMS=('word','cross','third')
def assess(ds,r,tr):
    db=r['db'];sql=r['sqls'];base=r['selected']
    gs=groups(ds,db,sql)
    bs=signature(ds,db,base) if base else None
    pos=next((j for j,g in enumerate(gs) if bs is not None and signature(ds,db,sql[g[0]])==bs),None)
    before=parse(ds,db,base)
    bound=[bindings(s,ds,db) for s in tr]
    stats=Counter()
    if any(bound):stats['has_field_trace']=1
    flags=r['correct'];covered=any(flags) and not r['base']
    if covered:stats['covered_wrong']=1
    options={a:[] for a in ARMS}; opportunities=set()
    if before and pos is not None and pos<2 and len(gs)>=2:
        other=gs[1-pos]; current=gs[pos]
        for k in other:
            after=parse(ds,db,sql[k])
            if not after or after[0]!=before[0] or set(after[1])==set(before[1]):continue
            plus=set(after[1])-set(before[1]);minus=set(before[1])-set(after[1])
            target=covered and flags[k]
            if target:
                opportunities.add('concrete_top2')
                relation='add' if not minus else 'drop' if not plus else 'swap'
                opportunities.add('reachable_'+relation)
                expected=set(after[1])
                # A separate donor explicitly names the complete projection,
                # including cases in which the alternative drops a column.
                if any(j not in other and b==expected for j,b in enumerate(bound)):
                    opportunities.add('complete_bound_top2')
            # Positive evidence for new fields. One-sided deletion needs different evidence.
            if not plus:continue
            q=r['q'].rsplit('|',1)[-1]
            words=all(named(f,q) for f in plus) and not any(named(f,q) for f in minus)
            external=[j for j,b in enumerate(bound) if j not in other and plus<=b and not minus&b]
            third=[j for j in external if j not in current]
            if target and external:opportunities.add('bound_top2')
            if target and words:opportunities.add('word_top2')
            if target and words and external:opportunities.add('cross_top2')
            if words:
                options['word'].append(k)
                if external:options['cross'].append(k)
                if third:options['third'].append(k)
    stats.update(opportunities)
    picks={a:v[0] if v else None for a,v in options.items()}
    return stats,picks
def inputs(ds):
    archive={d['did']:d for d in snapshots(ds)}
    canon=read(next(X.glob('e422*/paired_train_'+ds+'.json')))
    for r,b in zip(mirror(ds),canon):
        assert (r['did'],r['tid'],r['selected'])==(b['did'],b['tid'],b['sql'])
        tr=archive[r['did']]['turns'][r['tid']]['arms']['independent']['chains']
        yield dict(r,base=b['after']['ts']),[c['response'] or '' for c in tr]
def run(ds,rows,split):
    stats=Counter(); out=[]; events=[]
    for r,tr in rows:
        labels={a:r['base'] for a in ARMS}
        if r['tid']:
            stats['followups']+=1
            counts,picks=assess(ds,r,tr);stats.update(counts)
            if counts['concrete_top2'] or any(v is not None for v in picks.values()):
                events.append(dict(did=r['did'],tid=r['tid'],q=r['q'],db=r['db'],selected=r['selected'],sqls=r['sqls'],flags=r['correct'],base=r['base'],picks=picks,counts=counts))
            for a,k in picks.items():
                if k is not None:
                    labels[a]=bool(r['correct'][k]);stats[a+'_decisions']+=1
        out.append(dict(did=r['did'],base=r['base'],**labels))
    by=defaultdict(list)
    for o in out:by[o['did']].append(o)
    def flips(pairs):return [sum((not b and a) for b,a in pairs),sum((b and not a) for b,a in pairs)]
    report={}
    for a in ARMS:
        report[a]=dict(qm=flips([(o['base'],o[a]) for o in out]),im=flips([(all(o['base'] for o in g),all(o[a] for o in g)) for g in by.values()]))
    write(H/f'{split}_{ds}.json',dict(stats=stats,arms=report,events=events))
    print(ds,stats,report)
if __name__=='__main__':run(sys.argv[1],inputs(sys.argv[1]),'train')
