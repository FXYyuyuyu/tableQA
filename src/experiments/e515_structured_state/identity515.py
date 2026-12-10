"""Recover row identities only for row-preserving, single-table projections."""
import concurrent.futures,hashlib,json,re,sqlite3,subprocess,sys
from collections import Counter
from pathlib import Path
import httpx
from natural515 import BASE,HERE,CUE,ddl,read,sources,sqlglot,exp,base_slots,winner,sig,generated_signature,dbpath,lineage,model,sql_text,bind
def quoted(s):
    return '"'+s.replace('"','""')+'"'

def enrich(ds,db,sql,t):
    tree=sqlglot.parse_one(sql,read='sqlite')
    if any(tree.args.get(k) for k in ('joins','distinct','group','having','limit','offset','with','with_','qualify')) or len(list(tree.find_all(exp.Select)))!=1:return
    with sqlite3.connect(dbpath(ds,db).resolve().as_uri()+'?mode=ro',uri=True) as conn:
        pk=[r[1] for r in conn.execute('SELECT * FROM pragma_table_info(?)',(t['table'],)) if r[5]]
        if len(pk)!=1 or pk[0].lower()==t['column'].lower():return
        key=pk[0]
        # Require a deterministic one-to-one mapping from original rows to enriched rows.
        wide=tree.copy().select(exp.column(key,quoted=True),append=True).sql(dialect='sqlite')
        try:
            prior=conn.execute(sql).fetchmany(2001);rows=conn.execute(wide).fetchmany(2001)
            if len(rows)>2000 or Counter(prior)!=Counter((row[0],) for row in rows):return
        except sqlite3.Error:return
    return wide,key,[list(r) for r in rows[:8]]
def run(ds,split):
    _,base,pool,meta=sources(ds,split);fs=read(BASE/f'features_{split}_{ds}.json');slots=list(base_slots(ds,split,fs))
    allowed=None
    if split=='dev':allowed={x['i'] for x in read(HERE/f'natural_{ds}.json')['rows']}
    order=sorted(range(len(fs)),key=lambda i:hashlib.sha256(f'e515 identity {ds} {i}'.encode()).digest())
    panel={};seen=set();eligible=0
    for i in order:
        x=fs[i]
        if allowed is not None and i not in allowed:continue
        if not x['tid'] or not CUE.search(meta[i]['q'].rsplit('|',1)[-1]):continue
        k=slots[i-1];old=base[i-1]['sql'] if k is None else pool[i-1]['sqls'][k]
        t=lineage(ds,x['db'],old)
        if not t:continue
        ext=enrich(ds,x['db'],old,t)
        if ext is None:continue
        eligible+=1
        if len(panel)<24 and x['did'] not in seen:
            panel[i]=old,t,ext;seen.add(x['did'])
    def generate(z):
        i,arm=z;old,t,(wide,key,preview)=panel[i];r=fs[i]
        ctx=dict(schema=ddl(ds,r['db']),earlier_questions=[m['q'].rsplit('|',1)[-1] for m in meta[i-r['tid']:i]],current_request=meta[i]['q'].rsplit('|',1)[-1])
        val=f'{t["table"]}.{t["column"]}'
        ctx['previous']=dict(table='prior_result',displayed_column='value',source=val,sample=t['first_values'])
        if arm=='identity':
            ctx['previous'].update(entity_key=f'entity_id refers to {t["table"]}.{key}',sample_with_keys=preview)
        system='Write SQLite. prior_result is a queryable table containing the previous displayed rows. Use the dialogue to decide which earlier rows, entities, or values the current request concerns. Return a complete fenced sql query.'
        pl=dict(model='Qwen3-8B',temperature=0,top_p=1,max_tokens=640,chat_template_kwargs=dict(enable_thinking=False),messages=[dict(role='system',content=system),dict(role='user',content=json.dumps(ctx))])
        text=model(pl,0,client)['text'];return bind(sql_text(text or ''),'prior_result','value,entity_id' if arm=='identity' else 'value',wide if arm=='identity' else old)
    req=[(i,a) for i in panel for a in ('display','identity')]
    with httpx.Client(trust_env=False,timeout=180) as client,concurrent.futures.ThreadPoolExecutor(8) as ex:pred=dict(zip(req,ex.map(generate,req)))
    path=HERE/f'idjobs_{split}_{ds}.json';path.write_text(json.dumps(sorted(set((split,ds,fs[i]['db'],s,meta[i]['gold']) for (i,a),s in pred.items() if s))))
    subprocess.run([sys.executable,str(BASE/'grade_six.py'),str(path)],check=True)
    labels={tuple(j):r['ts'] for j,r in read(path.with_suffix('.labels'))}
    rows=[]
    for i,(old,t,extra) in panel.items():
        r=fs[i];ss=pool[i]['sqls'];groups=[sig(ds,r['db'],s) for s in ss];flags=r['flags'];k=winner(groups)
        row=dict(i=i,did=r['did'],db=r['db'],q=meta[i]['q'],previous=old,expanded=extra[0],archive=dict(slot=flags[0],y=k is not None and flags[k],cov=any(flags)))
        for a in ('display','identity'):
            s=pred[i,a];y=bool(labels.get((split,ds,r['db'],s,meta[i]['gold'])))
            ys=[y]+list(flags[1:]);k=winner([generated_signature(ds,r['db'],s)]+groups[1:])
            row[a]=dict(sql=s,slot=y,y=k is not None and ys[k],cov=any(ys))
        rows.append(row)
    (HERE/f'id_{split}_{ds}.json').write_text(json.dumps(dict(eligible=eligible,rows=rows),indent=1))
if __name__=='__main__':run(sys.argv[1],sys.argv[2])
