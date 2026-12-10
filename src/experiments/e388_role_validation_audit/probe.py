import importlib.util,sys,json,copy,pickle
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
H=Path(__file__).resolve().parent;R=H.parents[2];P=H.parent/'e387_role_decision'
sys.path[:0]=[str(P),str(R/'src'),str(R)]
sp=importlib.util.spec_from_file_location('e388_generator',P/'generate.py');G=importlib.util.module_from_spec(sp);sys.modules[sp.name]=G;sp.loader.exec_module(G)
from stream_transport import H as oldlog
import stream_transport
stream_transport.H=H
oldparse=G.parse

def used_fields(raw,choices,questions):
 try:
  x=json.loads(raw.split('</think>')[-1].strip());x={k:v for k,v in x.items() if k in ['relation_use','roles']}
 except (ValueError,TypeError):return oldparse(raw,choices,questions)
 return oldparse(json.dumps(x),choices,questions)
def main():
 cfg,dialogs,tok,p=G.setup();rows={d['did']:d for d in map(json.loads,(P/'dialogs_sparc.jsonl').read_text().splitlines())};targets=json.loads((P/'discarded_role_fields_audit.json').read_text());out=[]
 for case in targets:
  did=case['did'];tid=case['tid'];i=int(did);d=dialogs[i];db=d['database_id'];G.G.TR._TLS.exclude_db=db;G.G.TR._TLS.partition=None;G.G.TR._TLS.excl=None
  client=G.G.StreamingClient('Qwen3-8B','http://127.0.0.1:8017/v1','EMPTY',retries=1,backoff=0,think=True);client._client=client._client.with_options(max_retries=0,timeout=300)
  c=G.Client(client,tok,did);c.case=G.BANK[G.OLD[did]['turns'][0]['arms']['p6_first']['requests'][0]['first_example_id']];c.schema=p._pm.get_db_prompt(p._args,db);c.mode='role_only';state=G.G.DialogueState(dialog_id=did,db_id=db)
  for t in rows[did]['turns'][:tid+1]:
   a=t['arms']['role_only']
   for req in a['requests']:
    c.cache[req['prompt_sha256']]=(a['role_decision']['raw'] if req['stage']=='plan' else a['response'],'e387_same_prefix')
  for j in range(tid+1):
   G.parse=used_fields if j==tid else oldparse;c.tid=j;c.questions=[x['utterance'] for x in d['interaction'][:j+1]];c.last=[];c.plan_record=dict(triggered=False);c.previous_sql=state.commits[-1].pred_sql if j else None;c.previous_state=rows[did]['turns'][j-1]['arms']['role_only']['grounded_state'] if j else None
   tr=G.G._run_turn(cfg,c,p,state,i,d,j);tr.pop('gold',None)
   if j<tid:assert tr['response']==rows[did]['turns'][j]['arms']['role_only']['response'] and tr['pred_sql']==rows[did]['turns'][j]['arms']['role_only']['committed_sql']
  assert c.plan_record['accepted'];assert c.plan_record['raw']==rows[did]['turns'][tid]['arms']['role_only']['role_decision']['raw']
  out.append(dict(did=did,tid=tid,db=db,question=tr['question'],before=rows[did]['turns'][tid]['arms']['role_only']['committed_sql'],after=tr['pred_sql'],response=tr['response'],plan=c.plan_record,requests=c.last,counts=dict(c.counts)))
  (H/'probe_outputs.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n');print('DONE',did,tid,flush=True)
 G.parse=oldparse
 sys.argv=['labels','sparc'];sp=importlib.util.spec_from_file_location('e388_eval',P/'evaluate.py');V=importlib.util.module_from_spec(sp);sys.modules[sp.name]=V;sp.loader.exec_module(V)
 base={(t['did'],t['tid']):t for t in json.loads((H.parent/'e383_baseline_interface/pool_sparc_scoped_values.json').read_text())};cache=pickle.loads((P/'candidate_cache.pkl').read_bytes());jobs=set()
 for x in out:
  b=base[x['did'],x['tid']]
  for k in ['before','after']:jobs.add(('sparc',x[k],b['gold'],x['db']))
 with ProcessPoolExecutor(8,initializer=V.E.B.init_worker) as pool:
  for key,result in pool.map(V.E.job_worker,sorted(jobs-cache.keys()),chunksize=1):cache[key]=result
 assert all(not cache[k]['error'] for k in jobs)
 for x in out:
  b=base[x['did'],x['tid']];x['pool_has_correct']=any(c['ok'] for c in b['cands'])
  for k in ['before','after']:
   v=cache['sparc',x[k],b['gold'],x['db']]['value'];x[k+'_labels']=v['labels'][v['sql']]['normal']
 wins=sum(x['after_labels']['ts'] and not x['before_labels']['ts'] for x in out);losses=sum(x['before_labels']['ts'] and not x['after_labels']['ts'] for x in out);novel=[(x['did'],x['tid']) for x in out if x['after_labels']['ts'] and not x['pool_has_correct']]
 report=dict(scope='six restored role-only triggers, fixed old prefixes; no full-history/IM/pool claims',cases=out,wins=wins,losses=losses,new_covered=novel,continue_full_train=bool(novel) and losses==0,unknowns=0)
 (H/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');print('RESULT',wins,losses,novel,flush=True)
if __name__=='__main__':main()
