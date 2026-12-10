import copy,json
import generate as G
cfg,dialogs,tok,p=G.setup();replayed=0;changed=[];budget_min=16000;facts_count=0
# Replay first requests and audit all archived SQL snapshots without generating target answers.
for i,d in enumerate(dialogs):
 db=d['database_id'];G.G.TR._TLS.exclude_db=db;G.G.TR._TLS.partition=None;G.G.TR._TLS.excl=None
 c=G.Client(None,tok,str(i));c.case=G.BANK[G.OLD[str(i)]['turns'][0]['arms']['p6_first']['requests'][0]['first_example_id']];assert c.case['db']!=db
 for mode,old_mode in [('control','p6_control'),('example','p6_first')]:
  c.mode=mode;c.tid=0;c.last=[];state=G.G.DialogueState(dialog_id=str(i),db_id=db)
  t=G.G._run_turn(cfg,c,p,state,i,d,0);old=G.OLD[str(i)]['turns'][0]['arms'][old_mode];assert t['response']==old['response'];replayed+=1
  if t['pred_sql']!=old['pred_sql']:changed.append(dict(did=str(i),mode=mode,before=old['pred_sql'],after=t['pred_sql']))
 for t in G.OLD[str(i)]['turns']:
  for mode in ['p6_control','p6_first']:
   a=t['arms'][mode];facts=G.snapshot(a['committed_sql'],G.R/f'data/sparc/database/{db}/{db}.sqlite',[q['utterance'] for q in d['interaction'][:t['tid']+1]]);assert facts['sql_sha256']==G.hashlib.sha256(a['committed_sql'].encode()).hexdigest();facts_count+=1
G.G.write('preflight.json',dict(pass_check=True,first_requests_replayed=replayed,archived_snapshots_checked=facts_count,changed_first_submissions=changed,no_new_model_calls=True))
print('PASS',replayed,facts_count,changed)
