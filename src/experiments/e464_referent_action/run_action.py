from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json,sys
from actions import compile_action,FORMAT
H=Path(__file__).resolve().parent;E=H.parent
PREV=E/'e462_referent_generation'
sys.path.insert(0,str(PREV))
from run_trial import g,trigger,relations,schema_map,_extract_sql

class Client(g.P3Client):
    def __init__(self,tok,did,refs,schema):
        super().__init__(tok,8017+int(did)%2,lambda k,m,b,p:g.request(k,m,b,p,H))
        self.refs=refs;self.schema=schema;self.used=[];self.action='no_offer'
    def chat(self,messages,max_tokens,think=False):
        if not self.refs:return super().chat(messages,max_tokens,think)
        modified=[dict(m) for m in messages]
        modified[0]['content']='Write SQLite for the current question in a multi-turn conversation. '+FORMAT
        answer=super().chat(modified,max_tokens,think)
        raw=_extract_sql(answer)
        s,self.action=compile_action(answer,raw,self.refs,self.schema)
        if self.action in ('entity','display'):self.used=[self.action]
        return 'EDIT: '+self.action+'\nSQL: '+s

def run(ds,d,schema,cfg,pp,tok):
    did=d['did'];db=d['db'];dst=H/'dialogs'/f'mirror-{ds}-{did}.json'
    if dst.exists():return
    plain=g.read(PREV/'dialogs'/dst.name)
    states={a:g.DialogueState(did,db) for a in ('plain','closed')}
    path=g.ROOT/'data'/ds/'database'/db/(db+'.sqlite')
    results=[]
    for j,q in enumerate(d['qs']):
        arms={'plain':plain[j]['arms']['plain']}
        for a in ('local','closed'):
            st=states['closed' if a=='closed' else 'plain']
            refs=relations(st.commits[-1].pred_sql,schema) if j>=d['first'] and trigger(q,d['qs'][j-1]) else {}
            used=[];ids=[];action='no_offer'
            if j<d['first'] or (not refs and st.commits[-1].pred_sql==states['plain'].commits[-1].pred_sql):
                s=arms['plain']['sql'];ids=arms['plain']['requests']
            else:
                client=Client(tok,did,refs,schema)
                st._fb_note=('Previous turn relations available to the compiler: '+json.dumps({k:v[0] for k,v in refs.items()})+'\n') if refs else ''
                reply=g.edit(cfg,client,pp,st,db,q,None)
                s=g.snap_literals(g.structured_postprocess(reply,str(path)),g.build_value_map(str(path)))
                used,ids,action=client.used,client.ids,client.action
            arms[a]=dict(sql=s,used=used,offered=list(refs),requests=ids,action=action)
        for a,st in states.items():
            s=arms[a]['sql'];st.commit(j,q,s,s)
        results.append(dict(did=did,db=db,tid=j,q=q,arms=arms))
    g.write(dst,results)

if __name__=='__main__':
    for sub in ('requests','dialogs'):(H/sub).mkdir(exist_ok=True)
    tok=g.AutoTokenizer.from_pretrained('/data/fxy/models/qwen3-8b',local_files_only=True)
    for ds in ('cosql','sparc'):
        panel=g.read(PREV/f'panel_mirror_{ds}.json');g.write(H/f'panel_mirror_{ds}.json',panel)
        cfg=g.RunConfig.from_yaml(str(g.ROOT/'src/runs'/g.RUNS[ds]/'config.yaml'));pp=g.make_prompter(cfg)
        schemas={m['db_id']:schema_map(m) for m in g.read(g.ROOT/'data'/ds/'tables.json')}
        with ThreadPoolExecutor(20) as pool:list(pool.map(lambda d:run(ds,d,schemas[d['db']],cfg,pp,tok),panel))
