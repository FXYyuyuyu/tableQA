"""Cross four binary generator factors on matched prefixes; all requests cached by content."""
import concurrent.futures,hashlib,itertools,json,re,sqlite3,sys,time
from pathlib import Path
import httpx
H=Path(__file__).resolve().parent;X=H.parent
sys.path.insert(0,str(next(X.glob('e498_*'))))
from build import sources,read,signature,dbpath,quote
from functools import lru_cache
def digest(x):return hashlib.sha256(x.encode()).hexdigest()
@lru_cache(None)
def schema(ds,db):
    with sqlite3.connect(dbpath(ds,db).resolve().as_uri()+'?mode=ro',uri=True) as c:
        tables=c.execute("select name,sql from sqlite_master where type='table' and name not like 'sqlite_%' order by name").fetchall()
        examples={t:c.execute('select * from '+quote(t)+' limit 1').fetchone() for t,_ in tables}
    return '\n'.join(s for _,s in tables),examples
def panel(ds,split):
    source='dev' if split=='natural' else split
    _,b,p,m=sources(ds,source);f=read(next(X.glob('e498*/features_'+source+'_'+ds+'.json')))
    previous=[];rows=[]
    for i,r in enumerate(f):
        if not r['tid']:previous=[]
        previous=previous+[m[i]['q']]
        if r['tid']:
            cat='blind' if not any(r['flags']) else 'miss' if not r['base'] else 'right'
            rows.append(dict(i=i,did=r['did'],tid=r['tid'],db=r['db'],q=previous,prior=b[i-1]['sql'],cat=cat))
    order=sorted(rows,key=lambda r:digest(str((499,ds,split,r['i']))))
    picked=[];used=set()
    if split=='natural':
        excluded={r['did'] for r in read(H/f'panel_dev_{ds}.json')['rows']}
        # Select by prefix IDs alone. Labels below only annotate returned rows.
        for r in order:
            if r['did'] not in used and r['did'] not in excluded:
                picked.append(r);used.add(r['did'])
                if len(picked)==48:break
        return picked
    for cat,n in zip(('blind','miss','right'),(4,2,2) if split=='train' else (12,6,12)):
        subset=[r for r in order if r['cat']==cat and r['did'] not in used]
        count=0
        for r in subset:
            if r['did'] in used:continue
            picked.append(r);used.add(r['did']);count+=1
            if count==n:break
    return picked
def generate(ds,split,cells):
    rows=panel(ds,split);root=H/'cache';root.mkdir(exist_ok=True)
    def task(arg):
        r,arm=arg
        focused=arm in ('focus','delta','focus_think','focus_think_rows')
        virtual=arm in ('view','viewback')
        hist,think,method,ev=(1,0,int(arm=='viewback'),0) if virtual else (1,int('think' in arm),0,int(arm.endswith('_rows'))) if focused else map(int,arm)
        ddl,examples=schema(ds,r['db']);ctx=dict(schema=ddl,questions=r['q'])
        if hist:ctx['previous_submission']=r['prior']
        if virtual:
            with sqlite3.connect(dbpath(ds,r['db']).resolve().as_uri()+'?mode=ro',uri=True) as con:
                deadline=time.monotonic()+2
                con.set_progress_handler(lambda:int(time.monotonic()>deadline),10000)
                try:
                    cur=con.execute('SELECT * FROM ('+r['prior'].strip().rstrip(';')+') LIMIT 0')
                    ctx['temporary_relation']={'name':'prior_answer','columns':[v[0] for v in cur.description]}
                except sqlite3.Error:pass
        if ev:ctx['one_observed_row_per_table_in_schema_order']=examples
        msg='Answer the latest question in this dialogue using SQLite. '
        if method:msg+='Work from the requested output backwards. First write three short lines: UNIT (what one output row represents), MEMBERS (which entities qualify, including inherited restrictions), FIELDS (only requested columns). Then produce the SQL.'
        else:msg+='Produce the SQL directly.'
        if virtual and 'temporary_relation' in ctx:msg+=' You may query the temporary relation prior_answer, which contains the exact displayed rows of the previous submission. Use its columns only if they preserve the required entity and multiplicity; you can instead use the original tables.'
        msg+=' Put the final query in one fenced sql block.'
        body=dict(model='Qwen3-8B',messages=[dict(role='system',content=msg),dict(role='user',content=json.dumps(ctx,default=str))],temperature=0,top_p=1,max_tokens=1792,chat_template_kwargs=dict(enable_thinking=bool(think)))
        if focused:
            segments=[q.strip() for q in r['q'][-1].split('|') if q.strip()]
            context=dict(schema=ddl,earlier_user_turns=r['q'][:-1],previous_submission=r['prior'])
            if ev:context['one_observed_row_per_table_in_schema_order']=examples
            instruction='Answer the current request at the end. Previous turns establish context.'
            if arm=='delta':instruction+=' Derive the output required now (entity rows, fields, count or other measure). Recover the population behind the previous query, including the inputs to any scalar aggregate. Apply only the newly requested change and retain restrictions still in force. If the topic resets, rebuild the query.'
            body['messages']=[dict(role='system',content=instruction+' Return only one SQLite query in a fenced sql block.'),
                dict(role='user',content=json.dumps(context)+'\nCURRENT REQUEST (including any clarification):\n'+'\n'.join(segments))]
        port=8017+int(r['did'])%2;key=digest(json.dumps([port,body],sort_keys=True));path=root/(key+'.json')
        if not path.exists():
            for attempt in range(3):
                try:
                    resp=client.post(f'http://127.0.0.1:{port}/v1/chat/completions',json=body);resp.raise_for_status();break
                except httpx.HTTPError:
                    if attempt==2:raise
                    time.sleep(2**attempt)
            response=resp.json();ch=response['choices'][0];raw=ch['message']['content'] or ''
            txt=raw.split('</think>')[-1] if '<think>' not in raw or '</think>' in raw else ''
            blocks=re.findall(r'```(?:sql|sqlite)?\s*(.*?)```',txt,re.I|re.S)
            sql=blocks[-1].strip() if blocks else (txt.strip() if re.match(r'^\s*(SELECT|WITH)\b',txt,re.I) else '')
            if virtual and re.search(r'\bprior_answer\b',sql,re.I) and 'temporary_relation' in ctx:
                cte='prior_answer AS ('+r['prior'].strip().rstrip(';')+')'
                if re.match(r'^WITH\s+',sql,re.I):sql=re.sub(r'^(WITH(?:\s+RECURSIVE)?\s+)',lambda m:m[1]+cte+', ',sql,count=1,flags=re.I)
                else:sql='WITH '+cte+' '+sql
            path.write_text(json.dumps(dict(sql=sql,answer=txt,finish=ch['finish_reason'],tokens=response['usage']['completion_tokens'])))
        return r['i'],arm,key
    with httpx.Client(trust_env=False,timeout=600) as client,concurrent.futures.ThreadPoolExecutor(32) as workers:
        keys=list(workers.map(task,itertools.product(rows,cells)))
    suffix='_views' if cells==['view','viewback'] else '_focus' if cells==['focus','delta'] else '_thinking' if cells==['focus_think','focus_think_rows'] else ''
    (H/f'panel_{split}_{ds}{suffix}.json').write_text(json.dumps(dict(rows=rows,keys=keys)))
if __name__=='__main__':generate(sys.argv[1],sys.argv[2],sys.argv[3:] or [''.join(p) for p in itertools.product('01',repeat=4)])
