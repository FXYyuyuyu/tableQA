import copy,json
import generate as G
cfg,dialogs,tok,p=G.setup();i=85;d=copy.deepcopy(dialogs[i]);d['interaction']=d['interaction'][:2];assert len(d['interaction'])==2
x=G.run_one(i,d,cfg,tok,p)
for m in ['state','combined']:
 a,b=x['turns'][0]['arms'][m],x['turns'][1]['arms'][m];assert b['read_state_sha256']==a['grounded_state']['sql_sha256'];assert b['committed_sql'] and b['requests'][0]['prompt_sha256']!=x['turns'][1]['arms']['control' if m=='state' else 'example']['requests'][0]['prompt_sha256']
G.G.write('smoke.json',dict(pass_check=True,dialogue=x,actual_history_readback_checked=True))
print('PASS',x['request_counts'])
