import copy
import generate as G
cfg,dialogs,tok,p=G.setup();xs=[]
for i in [85,16,319]:
 d=copy.deepcopy(dialogs[i]);d['interaction']=d['interaction'][:2];x=G.run_one(i,d,cfg,tok,p)
 for m in G.MODES:
  a,b=x['turns'][0]['arms'][m],x['turns'][1]['arms'][m];assert b['read_state_sha256']==a['grounded_state']['sql_sha256']
 xs.append(x)
assert any(t['arms']['role_contract']['role_decision']['triggered'] for x in xs for t in x['turns'])
G.G.write('smoke.json',dict(pass_check=True,dialogues=xs,history_readback=True,format_errors_retained=True));print('PASS',[x['request_counts'] for x in xs])
