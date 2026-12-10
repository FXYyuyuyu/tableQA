import generate as G
cfg=G.RunConfig.from_yaml(str(G.H/'cfg_sparc.yaml'));G.TR._DROP=set(G.json.loads((G.R/cfg.demo_drop).read_text()));raw=G.load_dialogues('sparc','train');ids=G.json.loads((G.R/cfg.dialog_ids).read_text());i=3;d=raw[ids[i]];db=d['database_id'];q=d['interaction'][0]['utterance'];d=dict(database_id=db,interaction=[dict(utterance=q,query='')]);G.TR._TLS.exclude_db=db
p=G.make_prompter(cfg);tok=G.AutoTokenizer.from_pretrained('/data/fxy/models/qwen3-8b',local_files_only=True);client=G.StreamingClient('Qwen3-8B','http://127.0.0.1:8017/v1','EMPTY',retries=1,backoff=0,think=True);client._client=client._client.with_options(max_retries=0,timeout=300);c=G.Client(client,tok,str(i),{},{});out={}
for mode in ['rewrite','scope']:
 c.mode=mode;c.last=[];messages=[dict(role='system',content=G.PLAN[mode]),dict(role='user',content='Database schema:\n'+p._pm.get_db_prompt(p._args,db)+'\n\nQuestion: '+q)];c.plan_text=c.call(messages,1600,{'think':False},'plan').split('</think>')[-1].strip();assert c.plan_text
 t=G._run_turn(cfg,c,p,G.DialogueState(dialog_id=str(i),db_id=db),i,d,0);t.pop('gold',None);assert t['pred_sql'] and len(c.last)==2 and t['question']==q;out[mode]=dict(plan=c.plan_text,trace=t,requests=c.last)
G.write('smoke.json',dict(pass_check=True,arms=out,counts=dict(c.counts)))
