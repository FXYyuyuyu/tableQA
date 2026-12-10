import copy,json
import generate as G
cfg,dialogs,tok,p=G.setup();eligible=json.loads((G.H/'role_scope_census.json').read_text())['cases'];case=min(eligible,key=lambda x:(int(x['did']),x['tid']));results=[]
for i,end in [(85,2),(int(case['did']),case['tid']+1)]:
 d=copy.deepcopy(dialogs[i]);d['interaction']=d['interaction'][:end];x=G.run_one(i,d,cfg,tok,p)
 for m in G.MODES:
  for j in range(1,len(x['turns'])):
   a,b=x['turns'][j-1]['arms'][m],x['turns'][j]['arms'][m];assert b['read_state_sha256']==a['grounded_state']['sql_sha256']
 results.append(x)
G.G.write('smoke.json',dict(pass_check=True,dialogues=results,history_readback=True,structural_trigger_case=case));print('PASS',[x['request_counts'] for x in results])
