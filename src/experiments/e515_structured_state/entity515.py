"""Entity-row views computed at execution time, plus three new frozen domains."""
import concurrent.futures,json,re,sqlite3
import httpx
import run515 as e
import build513 as build
import run513 as run
from views513 import bind
from feedback514 import solve
H=e.HERE
UNSEEN=[('orchards','groves','grove','grove_id','harvests','harvest','tons','zone','harvest year','harvest tons'),
        ('makerspaces','shops','shop','shop_id','workorders','workorder','hours','district','workorder year','workorder hours'),
        ('shelters','centers','center','center_id','intakes','intake','days','region','intake year','intake days')]
def setup_holdout(client):
    folder=H/'unseen';folder.mkdir(exist_ok=True)
    build.HERE=run.HERE=folder;build.DOMAINS=UNSEEN;build.build()
    docs=[d for d in e.chk.read(folder/'dialogues.json') if d['condition']=='far']
    (folder/'dialogues.json').write_text(json.dumps(docs,indent=1))
    def get(job):
        d,k=job;ctx=dict(schema=d['ddl'],history=[],current_user=d['turns'][0]['q'])
        pl=dict(model='Qwen3-8B',messages=[dict(role='system',content=run.MODES[k]+' Answer the current request in SQLite. Previous queries are provisional. Return one complete fenced sql query.'),dict(role='user',content=json.dumps(ctx))],temperature=0,top_p=1,max_tokens=640,chat_template_kwargs=dict(enable_thinking=False))
        return e.sql_text(e.model(pl,k,client)['text'] or '')
    tasks=[(d,k) for d in docs for k in range(7)]
    with concurrent.futures.ThreadPoolExecutor(20) as ex:roots=list(ex.map(get,tasks))
    first=[dict(family=d['family'],condition='far',turn=1,arm='base',sqls=roots[i*7:i*7+7]) for i,d in enumerate(docs)]
    (folder/'predictions.json').write_text(json.dumps(first))
    return folder
def entity(d,slot,root,domain,client):
    _,p,_,key,c,_,value,region,*_=domain
    view='listed_'+p
    q=d['turns'][-1]['q'];table=re.search(r'Back to the ([^:]+):',q)[1].replace(' ','_')
    # The extra view provides existing entity rows. Foreign key and display columns come from the schema.
    ctx=dict(schema=d['ddl'],available_relation=dict(name=view,columns=[key,'name',region],meaning=f'Rows of {p} that belong to the {table.replace("_"," ")}.',
            primary_key=key,related_records=f'{c}.{key} references {view}.{key}',
            example=f'SELECT e.{key} FROM {view} e'),earlier_questions=[t['q'] for t in d['turns'][:-1]],current_request=q)
    pl=dict(model='Qwen3-8B',temperature=0,top_p=1,max_tokens=640,chat_template_kwargs=dict(enable_thinking=False),
            messages=[dict(role='system',content=run.MODES[slot]+' The available named relation can be queried like a SQLite table. It already contains the listed entities. '+e.SQL_END),dict(role='user',content=json.dumps(ctx))])
    ans=e.model(pl,slot,client);generated=e.sql_text(ans['text'] or '')
    relation=f'SELECT p.* FROM {p} p WHERE p.{key} IN (SELECT {key} FROM {table})'
    if re.search(r'\b'+view+r'\b',generated,re.I):
        body=f'WITH {view} AS ({relation}) SELECT * FROM ({generated.strip().rstrip(";")})'
    else:body=generated
    return dict(generated=generated,body=body,sql=bind(body,table,key,root[slot]))
def main():
    groups=[(a,b,c) for a,b,c in e.COHORTS]
    with httpx.Client(timeout=180,trust_env=False) as client:
        unseen=setup_holdout(client)
        groups.append(('unseen',unseen,UNSEEN));all_rows=[]
        for label,folder,domains in groups:
            run.HERE=folder;run.execute.cache_clear()
            ds={x[0]:x for x in domains}
            docs={x['family']:x for x in e.chk.read(folder/'dialogues.json') if x['condition']=='far'}
            histories={x['family']:x['sqls'] for x in e.chk.read(folder/'predictions.json') if x['condition']=='far' and x['turn']==1 and x['arm']=='base'}
            if label=='unseen':
                records=[dict(family=f,db=d['db'],tier='previous',variants=dict(bare={},join={}),question=d['turns'][-1]['q'],gold=d['turns'][-1]['gold']) for f,d in docs.items()]
            else:records=e.chk.read(H/f'{label}.json')
            jobs={}
            with concurrent.futures.ThreadPoolExecutor(22) as ex:
                for r in records:
                    d=docs[r['family']];domain=ds[d['db']];root=histories[d['family']]
                    query=dict(d,turns=d['turns'][:-1]+[dict(q=r['question'],gold=r['gold'])])
                    r['entities']={}
                    for k in range(3):jobs[ex.submit(entity,query,k,root,domain,client)]=(r['entities'],str(k))
                    if label=='unseen':
                        for arm,slots in [('bare',range(7)),('join',[0])]:
                            for k in slots:jobs[ex.submit(e.generate,query,root,domain,k,arm,client)]=(r['variants'][arm],str(k))
                for fut in concurrent.futures.as_completed(jobs):
                    record,key=jobs[fut];record[key]=fut.result()
            (H/f'entity_{label}.json').write_text(json.dumps([dict(family=r['family'],tier=r['tier'],entities=r['entities'],**({'variants':r['variants']} if label=='unseen' else {})) for r in records],indent=1))
            byarm={};output=[]
            for r in records:
                f=r['family'];db=r['db'];d=docs[f];v=r['variants']
                for a in ('bare','join','entity','three_entity'):
                    x=dict(v['bare'])
                    if a=='join':x['0']=v['join']['0']
                    if a in ('entity','three_entity'):
                        for k in range(3 if a=='three_entity' else 1):x[str(k)]=r['entities'][str(k)]
                    slots=[x[str(k)] for k in range(7)];ss=[z['sql'] for z in slots];bodies=[z['body'] for z in slots]
                    ys=[run.grade(db,s,r['gold']) for s in ss];w=run.select(db,ss);y=w is not None and ys[w]
                    o=dict(panel=label,family=f,arm=a,tier=r['tier'],slot=ys[0],y=y,cov=any(ys))
                    output.append(o)
                    if r['tier']=='previous':
                        byarm.setdefault(a,[]).append(dict(family=f,condition='far',body=bodies,private=dict(y=y,flags=ys,sqls=ss,chosen=w)))
            for a,z in byarm.items():
                ck={v['family']:v for v in solve(z,folder,domains,allow_feedback=False)}
                for o in output:
                    if o['arm']==a and o['tier']=='previous':
                        rec=ck[o['family']];o.update(checked=rec['checked'],cross=rec['cross']['y'],cross_cov=rec['cross']['cov'])
            all_rows.extend(output);(H/'entities.json').write_text(json.dumps(all_rows,indent=1))
            print(label,len(output),flush=True)
if __name__=='__main__':main()
