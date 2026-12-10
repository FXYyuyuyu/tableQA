"""Post-hoc finite operation library on the declared result table only."""
import json
import checked514 as ch
import run513 as run
from continuation514 import continuation,bind
from nextrepair514 import errors

def library(cols):
    yield 'SELECT COUNT(*) FROM last_result'
    for col in cols.split(', '):
        expr=[col,f'COUNT(DISTINCT {col})',f'MIN({col})',f'MAX({col})']
        if col!='member_name':
            expr.extend([f'SUM({col})',f'AVG({col})',f'{col} + 1',f'{col} - 1',f'{col} + 2',f'{col} - 2'])
            yield f'SELECT COUNT(*) FROM last_result WHERE {col}=0'
        for e in expr:yield f'SELECT {e} FROM last_result'

def main():
    out=[]
    for folder,key in [('fresh','explore'),('confirm','confirm'),('prospective','prospective')]:
        data=ch.HERE/folder;run.HERE=data;run.execute.cache_clear()
        root=data if key=='prospective' else ch.HERE
        test={r['family']:r for r in ch.read(ch.HERE/f'strict_{key}.json')}
        prior={r['family']:r for r in ch.read(root/'scope.json')}
        views={v['family']:v for v in ch.read(data/'views.json')}
        docs={d['family']:d for d in ch.read(data/'dialogues.json')}
        for r in ch.read(root/'continuation.json'):
            f=r['family']
            if f not in docs or r['kind']!='dependent':continue
            d=docs[f];cols=continuation(d['turns'][-1]['q'])[0];p=prior[f];ck=test[f]
            row=dict(family=f,cohort=key,checked=p['initial_check'],cross=p['initial_cross'],matched=None)
            if p['valid']==0 and ck['checked_slot'] is not None:
                ops=[s for s in library(cols) if not errors(d['ddl'],cols,s)]
                if len(ops)==1:
                    row['matched']=ops[0];a=views[f]['private']['sqls'][ck['checked_slot']]
                    for arm,source in [('checked',a),('cross',ck['cross_child']['sql'] if ck['cross']['accepted'] else a)]:
                        sql=bind(ops[0],cols,source)
                        if run.execute(d['db'],0,sql) is not None:row[arm]=run.grade(d['db'],sql,r['gold'])
            out.append(row)
    (ch.HERE/'operations.json').write_text(json.dumps(out,indent=1))
if __name__=='__main__':main()
