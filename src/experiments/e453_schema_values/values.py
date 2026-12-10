from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
import sqlite3,json,sys
HERE=Path(__file__).resolve().parent
EXPS=HERE.parent
sys.path.insert(0,str(EXPS/'e447_relation_slot'))
import generate_slot as g
from generate_slot import gen

def sample_block(path,m):
    samples={}
    with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)) as con:
        con.text_factory=lambda v:v.decode(errors='replace')
        for t in m['table_names_original']:
            name='"'+t.replace('"','""')+'"'
            cur=con.execute('SELECT * FROM '+name+' LIMIT 3')
            samples[t]=dict(columns=[c[0] for c in cur.description],rows=[[str(v)[:64] if isinstance(v,(str,bytes)) else v for v in row] for row in cur.fetchall()])
    return '\nSample rows by table: '+json.dumps(samples,ensure_ascii=False)

def main():
    g.HERE=HERE
    g.MODES={'relation':g.MODES['relation']}
    for f in ('dialogs','requests'):(HERE/f).mkdir(exist_ok=True)
    for ds in gen.RUNS:
        panel=gen.read(EXPS/'e447_relation_slot'/f'panel_mirror_{ds}.json')
        gen.write(HERE/f'panel_mirror_{ds}.json',panel)
        schemas={}
        for m in gen.read(gen.ROOT/'data'/ds/'tables.json'):
            db=m['db_id']
            if not any(d['db']==db for d in panel):continue
            block=sample_block(gen.ROOT/'data'/ds/'database'/db/(db+'.sqlite'),m)
            schemas[db]={k+'_values':v+block for k,v in g.views(m).items()}
        with ThreadPoolExecutor(12) as pool:list(pool.map(lambda d:g.run(ds,d,schemas[d['db']]),panel))
        print(ds,len(panel),flush=True)
if __name__=='__main__':main()
