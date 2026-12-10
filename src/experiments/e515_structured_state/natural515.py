"""Compare raw versus typed previous-result interfaces on real dev follow-ups."""
import concurrent.futures, hashlib,json,re,sqlite3,subprocess,sys
from pathlib import Path
import httpx
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(next(HERE.parent.glob('e507_*'))))
from experiment507 import BASE,ddl,read,sources,sqlglot,exp,base_slots,winner,sig,generated_signature
from build import dbpath
from run515 import model,sql_text
from views513 import bind

ARMS=('bare','typed_values','stage','join')
CUE=re.compile(r'\b(those|these|them|their|they|that (?:list|group)|among|of the above|of the results)\b',re.I)

def lineage(ds,db,sql):
    try:
        tree=sqlglot.parse_one(sql,read='sqlite')
        if not isinstance(tree,exp.Select) or len(tree.expressions)!=1:return
        col=tree.expressions[0].unalias()
        if not isinstance(col,exp.Column) or col.is_star:return
        # Require the projected field to resolve in the immediate FROM / JOIN scope.
        from_=tree.args.get('from_') or tree.args.get('from')
        if from_ is None:return
        tables=[from_.this]+[j.this for j in tree.args.get('joins',[])]
        if tree.find(exp.CTE) or not all(isinstance(t,exp.Table) for t in tables):return
        with sqlite3.connect(dbpath(ds,db).resolve().as_uri()+'?mode=ro',uri=True) as con:
            matches=[]
            for table in tables:
                if col.table and col.table.lower()!=table.alias_or_name.lower():continue
                t=table.name
                for _,name,dtype,_,_,pk in con.execute('SELECT * FROM pragma_table_info(?)',(t,)):
                    if name.lower()==col.name.lower():matches.append((t,name,dtype,pk))
            if len(matches)!=1:return
            values=con.execute(sql.rstrip(';')).fetchmany(9)
            t,name,dtype,pk=matches[0]
            return dict(table=t,column=name,declared_type=dtype,primary_key=bool(pk),
                        first_values=[x[0] for x in values[:8]],truncated=len(values)>8)
    except Exception:return

def run(ds):
    _,base,pool,meta=sources(ds,'dev');fs=read(BASE/f'features_dev_{ds}.json')
    slots=list(base_slots(ds,'dev',fs))
    candidates=[]
    for i,x in enumerate(fs):
        if not x['tid'] or not CUE.search(meta[i]['q'].rsplit('|',1)[-1]):continue
        assert fs[i-1]['did']==x['did'] and fs[i-1]['tid']+1==x['tid']
        prev=slots[i-1];old=base[i-1]['sql'] if prev is None else pool[i-1]['sqls'][prev]
        typed=lineage(ds,x['db'],old)
        if typed:candidates.append((i,old,typed))
    candidates.sort(key=lambda item:hashlib.sha256(f'e515 {ds} {item[0]}'.encode()).digest())
    panel={};seen=set()
    for i,old,typed in candidates:
        if fs[i]['did'] in seen:continue
        seen.add(fs[i]['did']);panel[i]=(old,typed)
        if len(panel)==24:break
    def one(req):
        i,arm=req;old,t=panel[i];r=fs[i];history=[m['q'].rsplit('|',1)[-1] for m in meta[i-r['tid']:i]]
        ctx=dict(schema=ddl(ds,r['db']),earlier_questions=history,current_request=meta[i]['q'].rsplit('|',1)[-1],
                 available_relation='prior_result(value) is the displayed result of the immediately preceding request.')
        system='Answer the current request in SQLite. You may query prior_result like a table. Previous results may or may not be relevant. '
        if arm!='bare':
            ctx['state']=dict(last_user_question=history[-1],result_column={k:v for k,v in t.items() if k not in ('first_values','truncated')},
                              example_values=t['first_values'],preview_truncated=t['truncated'],
                              membership_pattern=f'"{t["table"]}"."{t["column"]}" IN (SELECT value FROM prior_result)')
        if arm=='join':
            del ctx['state']['example_values'],ctx['state']['preview_truncated']
        if arm=='stage':system+='First state your operation and how it uses the previous result; then write the query. '
        pl=dict(model='Qwen3-8B',temperature=0,top_p=1,max_tokens=640,chat_template_kwargs=dict(enable_thinking=False),messages=[dict(role='system',content=system+'Return the final SQLite in one fenced sql block.'),dict(role='user',content=json.dumps(ctx))])
        response=model(pl,0,client);body=sql_text(response['text'] or '')
        return bind(body,'prior_result','value',old)
    req=[(i,a) for i in panel for a in ARMS]
    print(ds,'eligible',len(candidates),'selected',len(panel),flush=True)
    with httpx.Client(timeout=180,trust_env=False) as client,concurrent.futures.ThreadPoolExecutor(12) as ex:
        seq=list(ex.map(one,req))
    queries=dict(zip(req,seq))
    jobs=[('dev',ds,fs[i]['db'],s,meta[i]['gold']) for (i,a),s in queries.items() if s]
    path=HERE/f'natural_jobs_{ds}.json';path.write_text(json.dumps(sorted(set(jobs))))
    subprocess.run([sys.executable,str(BASE/'grade_six.py'),str(path)],check=True)
    labels={tuple(j):v for j,v in read(path.with_suffix('.labels'))}
    rows=[]
    for i,(old,t) in panel.items():
        r=fs[i];ss=pool[i]['sqls'];sg=[sig(ds,r['db'],s) for s in ss];flags=list(map(bool,r['flags']));w=winner(sg)
        row=dict(i=i,did=r['did'],tid=r['tid'],q=meta[i]['q'],db=r['db'],prior_sql=old,lineage=t,
                 archive=dict(slot=flags[0],y=w is not None and flags[w],cov=any(flags)))
        for a in ARMS:
            s=queries[i,a];flag=bool(labels.get(('dev',ds,r['db'],s,meta[i]['gold']),{}).get('ts'))
            w=winner([generated_signature(ds,r['db'],s)]+sg[1:]);ys=[flag]+flags[1:]
            row[a]=dict(sql=s,slot=flag,y=w is not None and ys[w],cov=any(ys))
        rows.append(row)
    (HERE/f'natural_{ds}.json').write_text(json.dumps(dict(eligible=len(candidates),rows=rows),indent=1))
if __name__=='__main__':run(sys.argv[1])
