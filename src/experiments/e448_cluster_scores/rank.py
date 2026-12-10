"""Database-held-out slot reliability, causal trajectory support, and Top-2 evidence."""
from collections import Counter,defaultdict
from functools import lru_cache
import json,math,pickle,re,sys
from pathlib import Path
from sqlglot import exp,parse_one,errors
HERE=Path(__file__).resolve().parent
EXPS=HERE.parent
ARCH=EXPS/'e392_history_factorial'
sys.path.insert(0,str(ARCH))
from evaluate_full import E,V
sys.path.insert(0,str(EXPS/'e422_observed_exclusion'))
from guard import submit

def read(path):return json.loads(path.read_text())
def write(path,obj):path.write_text(json.dumps(obj,ensure_ascii=False))
def words(s):return set(re.findall(r'[a-z0-9]+',s.casefold()))
@lru_cache(30000)
def features(q,sql,empty):
    try:t=parse_one(sql,read='sqlite')
    except (errors.SqlglotError,ValueError):return 0
    if not isinstance(t,exp.Select):return 0
    txt=q.casefold()
    lits={str(x.this).casefold() for x in t.find_all(exp.Literal) if x.find_ancestor(exp.Where,exp.Having)}
    grounded=sum(bool(re.search(r'(?<!\w)'+re.escape(v)+r'(?!\w)',txt)) for v in lits if v)
    entities=set().union(*(words(x.name) for x in t.find_all(exp.Table))) & (words(txt)-{'the','a','of','in','by'})
    subtotal=.35*min(2,grounded)+.2*min(2,len(entities))
    # Require both named columns to be adjacent to 'and' in the question, across the pool's schema at call site.
    neg=re.search(r"\b(?:not|no|without|except|never|excluding)\b|n't",txt)
    return subtotal-(.65 if empty and not neg else 0)

def nominated(q,fields):
    head=re.split(r'\b(?:where|whose|with|having|from|for|among)\b',q.casefold())[0]
    return any(a!=b and a in fields and b in fields for a,b in re.findall(r'\b(\w+)\s+and\s+(\w+)\b',head))

def fit(rows,db):
    w=[]
    for first in (True,False):
        controls=[r for r in rows if r['db']!=db and (not r['tid'])==first]
        scores=[(1+sum(r['flags'][k] for r in controls))/(len(controls)+2) for k in range(7)]
        h=[max(.05,math.log(s/(1-s))) for s in scores]
        w.append([v*7/sum(h) for v in h])
    return w

def pick(table,row,S,default,mode,weights,prev,previous_q):
    groups=defaultdict(list)
    for k,c in enumerate(row['cands']):
        x=S.exq(c['sql'],row['db']) if c['sql'] else None
        if x is not None:groups[x['sig']].append(k)
    if not groups or mode=='base':return default
    def representative(g):
        if default['slot'] in g:return default
        return S.select(dict(row,cands=[row['cands'][k] for k in g]),prune=False,use_route=False)
    scores=[]
    for g in groups.values():
        total=sum((weights[k] if mode!='uniform' else 1.)+(.25 if mode in ('trajectory','combined') and k in prev else 0) for k in g)
        scores.append((total,default['slot'] in g,-g[0],g))
    scores.sort(reverse=True)
    winner=scores[0][-1]
    if mode=='combined' and len(scores)>1 and (scores[0][0]-scores[1][0]<1 or len(winner)<=3):
        adjusted=[]
        for vote,tie,slot,g in scores[:2]:
            c=representative(g); ex=S.exq(c['sql'],row['db']);q=row['q']
            score=features(q,c['sql'],ex['n']==0)-(.45 if table and ex['ncol']==1 else 0)
            if previous_q and re.search(r'\b(those|these|them|their)\b',q,re.I):
                score+=.15*features(previous_q,c['sql'],False)
            adjusted.append((vote+score,tie,slot,g))
        winner=max(adjusted)[-1]
    return representative(winner)

def main():
    cache=pickle.loads((ARCH/'candidate_cache.pkl').read_bytes())
    systems=E.load_frozen()
    for ds in ('sparc','cosql'):
        S=systems[ds]['S'];base=read(ARCH/f'selected_{ds}_independent.json')
        canonical=read(EXPS/'e422_observed_exclusion'/f'paired_train_{ds}.json')
        archive={g['did']:g for g in map(json.loads,(ARCH/f'dialogs_{ds}.jsonl').open())}
        tables=read(EXPS/'e383_baseline_interface'/f'pool_{ds}_scoped_values.json')
        cols={m['db_id']:{c.lower() for i,c in m['column_names_original'] if i>=0} for m in read(EXPS.parents[1]/'data'/ds/'tables.json')}
        weights_data=[];outputs=[]
        for t,cal in zip(tables,read(HERE/f'calibration_{ds}.json')):
            slots=archive[t['did']]['turns'][t['tid']]['arms']['independent']['chains']
            cands=[];flags=[]
            for k,tr in enumerate(slots):
                assert t['q']==tr['question']
                raw=tr['pred_sql'];p=cache[ds,raw,t['gold'],t['db']]['value'];s=p['sql']
                for sql,ex in p['executions'].items():S._E[t['db'],sql]=ex
                assert (t['did'],t['tid'],s)==(cal['did'],cal['tid'],cal['sqls'][k])
                flags.append(cal['flags'][k])
                cands.append(dict(slot=k,raw=raw,sql=s,r4=p['r4']))
            t['cands']=cands
            weights_data.append(dict(db=t['db'],tid=t['tid'],flags=flags))
            outputs.append(dict(did=t['did'],tid=t['tid'],db=t['db'],arms={}))
        weights={db:fit(weights_data,db) for db in set(t['db'] for t in tables)}
        write(HERE/f'weights_{ds}.json',weights)
        for mode in ('base','uniform','prior','trajectory','combined'):
            S.set_ctx(tables);selector=V.C.Selector(S)
            for i,(t,event,old,ref) in enumerate(zip(tables,outputs,base,canonical)):
                if not t['tid']:prev=set();state=None;previous_q=''
                selector.index=i
                default=selector.choose(t);db=t['db']
                chosen=pick(nominated(t['q'],cols[db]),t,S,default,mode,weights[db][int(bool(t['tid']))],prev,previous_q)
                if chosen!=default:
                    selector.ledger[str(t['did'])]=V.C.T.contract(chosen['sql'],db,t['q'])
                sql,state,_=submit(t['q'],chosen['sql'],EXPS.parents[1]/'data'/ds/'database'/db/(db+'.sqlite'),state)
                if mode=='base':
                    assert (t['did'],t['tid'],sql,chosen['slot'])==(ref['did'],ref['tid'],ref['sql'],old['slot'])
                obs=S.exq(sql,db) if sql else None
                prev={c['slot'] for c in t['cands'] if c['sql'] and (x:=S.exq(c['sql'],db)) and obs and x['sig']==obs['sig']}
                event['arms'][mode]=dict(sql=sql,slot=chosen['slot'])
                previous_q=t['q']
        write(HERE/f'rank_train_{ds}.json',outputs)
        print(ds,len(outputs),flush=True)
if __name__=='__main__':main()
