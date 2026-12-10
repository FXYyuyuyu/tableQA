"""Conservative descriptive census from training annotations, isolated from inference."""
from collections import Counter,defaultdict
from pathlib import Path
import json
H=Path(__file__).resolve().parent
ROOT=H.parents[2]
def descriptors(t):
    sql=t.get('sql')
    if not sql or any(sql.get(k) for k in ('groupBy','having','orderBy','limit','intersect','except','union')):return None
    tables=sql['from']['table_units']
    if len(tables)!=1 or tables[0][0]!='table_unit' or sql['from']['conds']:return None
    distinct,columns=sql['select']
    if distinct or not columns or any(a or v[0] or v[1][0] or v[1][2] or v[2] is not None for a,v in columns):return None
    where=sql['where']
    if any(x!='and' for x in where[1::2]):return None
    if any(isinstance(v,(dict,list)) for cond in where[::2] for v in cond[3:]):return None
    return tables[0][1],set(json.dumps(c,sort_keys=True) for c in where[::2]),set(v[1][1] for _,v in columns)
def main():
    result={}
    for ds in ('sparc','cosql'):
        counts=Counter();dbs=defaultdict(set);cases=defaultdict(list);total=0
        for i,d in enumerate(json.loads((ROOT/'data'/ds/'train.json').read_text())):
            turns=d['interaction']
            for j,(a,b) in enumerate(zip(turns,turns[1:]),1):
                total+=1;x,y=descriptors(a),descriptors(b)
                if not x or not y or x[0]!=y[0] or not x[1]:continue
                def classify(old,new):
                    if old<=new:return 'retained'
                    if old.isdisjoint(new):return 'replaced'
                    return None
                row=classify(x[1],y[1]);view=classify(x[2],y[2])
                if row is None or view is None:continue
                key=row+'_'+view;counts[key]+=1;dbs[key].add(d['database_id'])
                if len(cases[key])<4:cases[key].append(dict(did=i,tid=j,db=d['database_id'],previous=a['utterance'],current=b['utterance'],previous_sql=a['query'],current_sql=b['query']))
        result[ds]=dict(all_transitions=total,counts=counts,databases={k:len(s) for k,s in dbs.items()},examples=cases)
    (H/'census.json').write_text(json.dumps(result,indent=2,ensure_ascii=False))
if __name__=='__main__':main()
