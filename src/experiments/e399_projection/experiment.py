"""Frozen seven-candidate selection diagnostics on both dev sets."""
import json
import os
import pickle
import re
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
import sqlglot
from sqlglot import exp

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[2]
SRC=OUT.parent/'e396_dev_history'
sys.path.insert(0,str(SRC))
from audit_chapter import paired, read

@lru_cache(None)
def parse(sql):
    try:
        expr=sqlglot.parse_one(sql,read="sqlite")
        return expr if isinstance(expr,exp.Select) else None
    except sqlglot.errors.SqlglotError:
        return None

@lru_cache(None)
def conn(db):
    return sqlite3.connect(f"file:{ROOT}/data/sparc/database/{db}/{db}.sqlite?mode=ro",uri=True)

@lru_cache(None)
def pk(db,table):
    name=table.replace('"','""')
    cols=conn(db).execute(f'PRAGMA table_info("{name}")').fetchall()
    return [c[1] for c in sorted(cols,key=lambda r:r[5]) if c[5]]

@lru_cache(2048)
def identities(db,sql):
    ast=parse(sql)
    if ast is None or any(ast.args.get(x) for x in ('distinct','group','having','limit','order','offset','with_','qualify')):return None
    if len(list(ast.find_all(exp.Select)))!=1 or ast.find(exp.AggFunc,exp.Window,exp.Subquery):return None
    if not all(isinstance(x.unalias(),(exp.Column,exp.Star)) for x in ast.expressions):return None
    tables=sorted(ast.find_all(exp.Table),key=lambda x:x.name.lower())
    names=tuple(t.name.lower() for t in tables)
    if not tables or len(set(names))!=len(names):return None
    cols=[]
    for t in tables:
        keys=pk(db,t.name)
        if not keys:return None
        cols.extend(exp.column(k,table=t.alias_or_name,quoted=True) for k in keys)
    probe=ast.copy();probe.set('expressions',cols)
    con=conn(db);deadline=time.monotonic()+2
    con.set_progress_handler(lambda:int(time.monotonic()>deadline),10000)
    try:
        rows=con.execute(probe.sql(dialect='sqlite')).fetchmany(20001)
        if not rows or len(rows)>20000:return None
        return names,tuple(sorted(map(repr,rows)))
    except sqlite3.Error:return None
    finally:con.set_progress_handler(None,0)

def words(s):
    return {x.rstrip('s') for x in re.findall(r'[a-z0-9]+',re.sub(r'([a-z])([A-Z])',r'\1 \2',s).lower())}

def rank(sql,q):
    cols=parse(sql).expressions
    question=words(q)
    hits=sum(bool(words(c.unalias().name)) and words(c.unalias().name)<=question for c in cols)
    return hits,-(len(cols)-hits)

def grain(db,q,pool,sigs,base_sig,stats):
    groups=defaultdict(list)
    for k,sql in enumerate(pool):
        identity=identities(db,sql)
        if identity and sigs[k] is not None:groups[identity].append(k)
    if not groups:return None
    stats['eligible_turns']+=1
    ordered=sorted(groups.values(),key=len,reverse=True)
    g=ordered[0]
    if len(ordered)>1 and len(ordered[1])==len(g):return None
    if len({sigs[k] for k in g})<2 or len(g)<=max(Counter(s for s in sigs if s is not None).values()):return None
    stats['split_winners']+=1
    ranks={k:rank(pool[k],q) for k in g}
    best=max(ranks.values())
    if best[0]==0:return None
    winners=[k for k in g if ranks[k]==best]
    if len({sigs[k] for k in winners})==1 and sigs[winners[0]]!=base_sig:return winners[0]
    return None

def terms(node):
    if isinstance(node,exp.And):return terms(node.left)+terms(node.right)
    return [node]

def binding(node):
    if isinstance(node,exp.EQ):
        for a,b in [(node.left,node.right),(node.right,node.left)]:
            if isinstance(a,exp.Column) and isinstance(b,exp.Literal):return a.sql().lower(),str(b.this).lower()
    return None

def query_minus_condition(previous,sql,q,pool):
    old=parse(previous);ast=parse(sql)
    if old is None or ast is None or not old.args.get('where') or not ast.args.get('where'):return None
    prev={binding(t) for t in terms(old.args['where'].this)}
    projected={x.unalias().name.lower() for x in ast.expressions if isinstance(x.unalias(),exp.Column)}
    predicates=terms(ast.args['where'].this)
    for i,t in enumerate(predicates):
        v=binding(t)
        if not v or v not in prev:continue
        col=v[0].split('.')[-1].strip('"')
        if col not in projected or not words(col)<=words(q) or v[1] in q.lower():continue
        other=ast.copy();remain=[n.copy() for j,n in enumerate(predicates) if i!=j]
        other.set('where',exp.Where(this=exp.and_(*remain)) if remain else None)
        for k,s in enumerate(pool):
            if parse(s)==other:return k
    return None

def run():
    os.environ['EXPERIMENT_OUT']=str(OUT)
    path=OUT.parent/'e345_dev_fullstack/run.py'
    ns={'__name__':'definitions_only','__file__':str(path)}
    exec(compile(path.read_text(),str(path),'exec'),ns)
    import sel as S
    work=pickle.loads((SRC/'history/work_cache.pkl').read_bytes())
    report={}
    for ds in ('sparc','cosql'):
        rows=read(OUT.parent/'e273_select_train'/f'cache_dev_e335ng_{ds[0]}.json')
        for r in rows:r['cands']=r['cands'][:7]
        core=ns['formal_candidates'](ds,rows,S)
        paired_rows=read(SRC/'history'/f'paired_{ds}.json')
        base=ns['load_predictions'](OUT.parent/'e358_select_fullstack'/f'pred_{ds}_typed_select.sql',rows)
        stats=Counter();events=[];prev={}
        for r,t,b,pr in zip(rows,core,base,paired_rows):
            assert (r['did'],r['tid'],r['db'])==(pr['did'],pr['tid'],pr['db'])
            pool=[c['sql'] or '' for c in t['cands']]
            gold=' '.join(r['gold'].strip('\t ;').split());db=r['db']
            def labels(sql):
                val=work['label',(ds,sql or 'SELECT *',gold,db)]
                assert not val['error'];return val['value']
            def signature(sql):
                v=work.get(('execute',(sql,db)))
                return v['value']['sig'] if v and v['value'] else None
            ref=pr['arms']['typed_select']
            assert labels(b)==ref['final'] and [labels(s)['ts'] for s in pool]==ref['slots']
            sigs=[signature(s) for s in pool]
            baseline_sig=signature(b)
            if baseline_sig is None and b not in pool:
                # Evaluate execution equivalence of final rewrites with the frozen cap.
                dbconn=conn(db);deadline=time.monotonic()+2
                dbconn.set_progress_handler(lambda:int(time.monotonic()>deadline),10000)
                try:
                    cur=dbconn.execute(b); cols=tuple(c[0].lower() for c in cur.description)
                    data=[tuple('' if x is None else str(x) for x in row) for row in cur.fetchmany(20000)]
                    baseline_sig=(tuple(sorted(data)),len(cols)) if data else ((),cols)
                except sqlite3.Error:pass
                finally:dbconn.set_progress_handler(None,0)
            before_split=stats['split_winners']
            k=grain(db,r['q'],pool,sigs,baseline_sig,stats)
            if ref['support']==1 and not ref['final']['ts']:
                stats['missed_singletons']+=1
                stats['singleton_in_split_turn']+=stats['split_winners']-before_split
            j=query_minus_condition(prev.get(r['did'],'') or ' ',b,r['q'],pool) if r['tid'] else None
            prev[r['did']]=pool[j] if j is not None else b
            cross=None
            if k is not None:
                old_id=identities(db,b)
                origin=('unavailable' if old_id is None else 'same' if old_id==identities(db,pool[k]) else 'different')
                stats['changed_identity_'+origin]+=1
                if origin=='different':cross=k
            for name,slot in [('grain',k),('cross_only',cross),('stale',j)]:
                sql=pool[slot] if slot is not None else b
                lab=labels(sql)
                pr['arms'][name]=dict(ref,final=lab)
                if sql!=b:
                    events.append(dict(mode=name,did=r['did'],tid=r['tid'],q=r['q'],before=b,after=sql,old=ref['final'],new=lab,support=ref['support']))
        report[ds]=dict(stats=stats,events=events,paired={m:paired(paired_rows,m,'typed_select') for m in ['grain','cross_only','stale']},metrics={})
        for m in ['grain','cross_only','stale','typed_select']:
            metrics={}
            for lab in ['em','ex','ts']:
                dialogs=defaultdict(list)
                for r in paired_rows:dialogs[r['did']].append(r['arms'][m]['final'][lab])
                metrics['QM-'+lab.upper()]=100*sum(map(sum,dialogs.values()))/len(rows)
                metrics['IM-'+lab.upper()]=100*sum(map(all,dialogs.values()))/len(dialogs)
            report[ds]['metrics'][m]=metrics
        print(ds,stats,report[ds]['metrics'],flush=True)
    (OUT/'report.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':run()
