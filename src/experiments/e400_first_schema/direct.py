"""Direct replacement with a witnessed same-column value, without requiring an alternate candidate."""
import json
import re
import sqlite3
import sys
from collections import defaultdict
from contextlib import closing
from functools import lru_cache
from selection import OUT,ROOT,exp,query,predicates,mentioned,load,dialogues,scored,words

@lru_cache(1024)
def db_values(db,col):
    table,field=(s.replace('"','""') for s in col)
    path=ROOT/'data/sparc/database'/db/(db+'.sqlite')
    with closing(sqlite3.connect('file:'+str(path)+'?mode=ro',uri=True)) as con:
        rs=con.execute(f'SELECT DISTINCT "{field}" FROM "{table}" LIMIT 1001').fetchall()
    return [r[0] for r in rs if isinstance(r[0],str) and len(r[0].strip())>=2] if len(rs)<=1000 else []

def propose(ds,db,q,prev,base):
    ast=query(ds,db,base)
    prior={(c,v) for c,v,_ in predicates(query(ds,db,prev))}
    current=list(predicates(ast))
    if not prior or not current or re.search(r'\b(?:except|or|and|between|before|after|earlier|later|than|not|from .+ to)\b',q,re.I):return None
    proposals=set()
    for col,old,_ in current:
        if (col,old) not in prior or mentioned(q,old):continue
        if sum(1 for c in ast.find_all(exp.Column) if (c.table,c.name)==col and c.find_ancestor(exp.Where,exp.Having))!=1:continue
        explicit_field=' '+' '.join(words(col[1]))+' ' in ' '+' '.join(words(q))+' '
        nums=re.findall(r'\b(?:18|19|20)\d\d\b',q)
        if 'year' in col[1].lower() and re.fullmatch(r'(?:18|19|20)\d\d',old) and len(nums)==1 and re.search(r'\b(?:in|for|during|what about|how about)\s+(?:the year\s+)?'+nums[0]+r'\b',q,re.I):
            val=nums[0]
        elif explicit_field or re.search(r'\b(?:how about|what about|instead)\b',q,re.I):
            matches=[s for s in db_values(db,col) if mentioned(q,s)]
            if len(matches)!=1:continue
            val=matches[0]
        else:continue
        target=ast.copy()
        for eq in target.find_all(exp.EQ):
            for c,v in [(eq.left,eq.right),(eq.right,eq.left)]:
                if isinstance(c,exp.Column) and (c.table,c.name)==col and isinstance(v,exp.Literal) and str(v.this).casefold()==old and eq.find_ancestor(exp.Where,exp.Having):
                    if not v.is_string and not val.isdigit():continue
                    v.set('this',val)
                    proposals.add(target.sql(dialect='sqlite'))
    return proposals.pop() if len(proposals)==1 else None

def main():
    cache,em=load();all_rows={};events=defaultdict(list)
    for ds in ('sparc','cosql'):
        rows=[]
        for seq in dialogues(ds,cache,em):
            prev=None
            for r in seq:
                k=r['k'];base=r['sql'][k];alt=propose(ds,r['db'],r['q'],prev,base) if prev else None
                rows.append(dict(did=r['did'],tid=r['j'],baseline=r['lab'][k],direct=r['lab'][k]))
                if alt:events[ds].append(dict(index=len(rows)-1,did=r['did'],tid=r['j'],q=r['q'],before=base,after=alt))
                prev=alt or base
        all_rows[ds]=rows
    (OUT/'direct_proposals.json').write_text(json.dumps(events,indent=2))
    sys.path.insert(0,str(OUT.parent/'e392_history_factorial'))
    from evaluate_full import E,V
    result={}
    for ds,rows in all_rows.items():
        refs={(str(t['did']),t['tid']):t for t in json.loads((OUT.parent/'e383_baseline_interface'/f'pool_{ds}_scoped_values.json').read_text())}
        for e in events[ds]:
            t=refs[e['did'],e['tid']];g=t['gold'];db=t['db']
            lab=E.target_label(ds,e['after'],g,db)['normal']
            _,v=V.em_worker((e['after'],g,db));assert not v['error']
            e['new']=dict(lab,em=v['value']);rows[e['index']]['direct']=e['new'];e['old']=rows[e['index']]['baseline']
        result[ds]=dict(events=events[ds],metrics=scored(rows,'direct','baseline'))
        print(ds,len(events[ds]),result[ds]['metrics']['QM-TS'],flush=True)
    (OUT/'direct_report.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':main()
