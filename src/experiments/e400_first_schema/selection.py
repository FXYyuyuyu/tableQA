"""Two conservative, inference-only interventions on the frozen e392 train pools."""
import json
import re
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

import sqlglot
from sqlglot import exp
from sqlglot.optimizer.normalize_identifiers import normalize_identifiers

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
sys.path.insert(0,str(OUT.parent/'e398_followup_ties'))
from review import load, dialogues

@lru_cache(None)
def catalog(ds):
    result={}
    for s in json.loads((ROOT/'data'/ds/'tables.json').read_text()):
        tables=s['table_names_original']
        result[s['db_id']]={t.lower():{c.lower() for k,c in s['column_names_original'] if k==i} for i,t in enumerate(tables)}
    return result

@lru_cache(32768)
def query(ds,db,sql):
    try:
        ast=normalize_identifiers(sqlglot.parse_one(sql,read='sqlite'), dialect='sqlite')
    except (sqlglot.errors.SqlglotError,AttributeError):
        return None
    if not isinstance(ast,exp.Select) or len(list(ast.find_all(exp.Select)))!=1 or ast.find(exp.Or) or ast.args.get('with_'):
        return None
    sources=list(ast.find_all(exp.Table))
    aliases={t.alias_or_name:t.name for t in sources}
    if not sources or len(set(aliases.values()))!=len(sources):return None
    schema=catalog(ds)[db]
    for c in ast.find_all(exp.Column):
        if c.is_star:return None
        opts=[table for alias,table in aliases.items() if (not c.table or alias==c.table) and c.name in schema.get(table,set())]
        if len(opts)!=1:return None
        c.set('table',exp.to_identifier(opts[0]))
    for t in sources:t.set('alias',None)
    return ast

def predicates(ast):
    if ast is None:return
    for clause in ('where','having'):
        root=ast.args.get(clause)
        if root is None:continue
        def flatten(x):
            return flatten(x.left)+flatten(x.right) if isinstance(x,exp.And) else [x]
        terms=flatten(root.this)
        for i,t in enumerate(terms):
            if not isinstance(t,exp.EQ):continue
            for col,lit in ((t.left,t.right),(t.right,t.left)):
                if not isinstance(col,exp.Column) or not isinstance(lit,exp.Literal):continue
                other=ast.copy()
                rest=[n.copy() for j,n in enumerate(terms) if j!=i]
                other.set(clause, type(root)(this=exp.and_(*rest)) if rest else None)
                yield (col.table,col.name),str(lit.this).casefold(),other

def mentioned(q,value):
    return bool(value.strip() and re.search(r'(?<!\w)'+re.escape(value)+r'(?!\w)',q,re.I))

def stale(q,previous,base,pool,stats):
    inherited={(col,val) for col,val,_ in predicates(previous)}
    winners=set()
    for col,old,without in predicates(base):
        if (col,old) not in inherited or mentioned(q,old):continue
        stats['unspoken_inherited_bindings']+=1
        for k,ast in enumerate(pool):
            if ast is None or ast==base:continue
            for field,new,rest in predicates(ast):
                if field!=col or new==old or not mentioned(q,new):continue
                if rest==without or ast==without:
                    winners.add(k)
    return winners

def words(s):
    s=re.sub(r'([a-z])([A-Z])',r'\1 \2',s)
    return [w[:-1] if len(w)>3 and w.endswith('s') and not w.endswith('ss') else w for w in re.findall('[a-z0-9]+',s.lower())]

def outputs(ast):
    if ast is None or any(not isinstance(c.unalias(),exp.Column) for c in ast.expressions):return ()
    return tuple(c.unalias().name for c in ast.expressions)

def projection(q,base,pool,stats):
    if base is None:return set()
    head=re.split(r'\b(?:where|whose|having|ordered|sorted|grouped|with|that|who (?:have|had|are)|for (?:each|every)|of (?:the|all|each|every))\b',q,maxsplit=1,flags=re.I)[0]
    if not re.search(r',|\band\b',head,re.I):return set()
    def body(ast):
        clone=ast.copy();clone.set('expressions',[exp.Star()]);return clone
    base_body=body(base)
    cluster=[k for k,a in enumerate(pool) if a is not None and body(a)==base_body]
    cols=set(c for k in cluster for c in outputs(pool[k]))
    phrase=' '+' '.join(words(head))+' '
    matched={c for c in cols if ' '+' '.join(words(c))+' ' in phrase}
    if len(matched)<2 or set(outputs(base))==matched:return set()
    stats['explicit_projection_disagreements']+=1
    return {k for k in cluster if len(outputs(pool[k]))==len(matched) and set(outputs(pool[k]))==matched}

def scored(rows,mode,ref):
    from scipy.stats import binomtest
    groups={}
    for r in rows:groups.setdefault(r['did'],[]).append(r)
    out={}
    for metric in ('ts','em','ex'):
        for unit,seq in [('QM',[[r] for r in rows]),('IM',list(groups.values()))]:
            counts=Counter((all(r[ref][metric] for r in g),all(r[mode][metric] for r in g)) for g in seq)
            wins,losses=counts[False,True],counts[True,False]
            out[f'{unit}-{metric.upper()}']=dict(n=len(seq),before=counts[True,True]+losses,after=counts[True,True]+wins,wins=wins,losses=losses)
            if unit=='IM':out[f'{unit}-{metric.upper()}']['exact_p']=binomtest(wins,wins+losses).pvalue if wins+losses else 1.
    return out

def main():
    cache,em=load();report={}
    for ds in ('sparc','cosql'):
        stats=Counter();events=[];rows=[]
        for seq in dialogues(ds,cache,em):
            prev=None
            for r in seq:
                k=r['k'];pool=[query(ds,r['db'],sql) if sig is not None else None for sql,sig in zip(r['sql'],r['sig'])]
                orig=pool[k]
                row=dict(did=r['did'],baseline=r['lab'][k])
                for mode,alts in [('stale',stale(r['q'],prev,orig,pool,stats)),('projection',projection(r['q'],orig,pool,stats))]:
                    # Abstain when choices have distinct normalized SQL, even if outputs coincide on the original DB.
                    j=min(alts) if alts and len({pool[x].sql() for x in alts})==1 else k
                    if mode=='stale':prev=pool[j]
                    row[mode]=r['lab'][j]
                    if j!=k:events.append(dict(mode=mode,did=r['did'],tid=r['j'],q=r['q'],before=r['sql'][k],after=r['sql'][j],old=r['lab'][k],new=r['lab'][j]))
                rows.append(row)
        report[ds]=dict(stats=stats,events=events,metrics={m:scored(rows,m,'baseline') for m in ('stale','projection')})
        print(ds,stats,[(m,v['QM-TS']) for m,v in report[ds]['metrics'].items()],flush=True)
    (OUT/'selection_report.json').write_text(json.dumps(report,indent=2))

if __name__=='__main__':main()
