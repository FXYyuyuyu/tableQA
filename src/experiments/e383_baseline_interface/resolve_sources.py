import importlib.util,json,sys
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];sys.path.insert(0,str(R/'src'))
from propose import canon,L
from mtsql.schema.scoped_values import snap_with_evidence
sp=importlib.util.spec_from_file_location('archived_parser',H.parent/'e363_parser_integrity/legacy_parser.py');P=importlib.util.module_from_spec(sp);sp.loader.exec_module(P)
census=json.loads((H/'value_census.json').read_text());resolved=[];events=json.loads((H/'value_changes.json').read_text())
for e in census['unreconstructed']:
 rows=list(map(json.loads,(R/'src/runs'/e['run']/'traces.jsonl').read_text().splitlines()));x=next(x for x in rows if str(x['dialog_id'])==str(e['did']) and x['turn_id']==e['tid']);db=R/f"data/{e['dataset']}/database/{x['db_id']}/{x['db_id']}.sqlite"
 pre=P._normalize_and_truncate(e['raw'],str(db));old=L.snap_literals(pre,L.build_value_map(str(db)));assert canon(old)==canon(e['pred']),e
 new,proof=snap_with_evidence(pre,db)
 if canon(new)!=canon(e['pred']):
  slot=next(r['slot'] for r in census['runs'] if r['run']==e['run'])
  events.append(dict(dataset=e['dataset'],split=e['split'],run=e['run'],slot=slot,did=str(e['did']),tid=e['tid'],db=x['db_id'],q=x['question'],gold=x['gold'],before=e['pred'],source=pre,after=new,origin='pre_snap_reconstructed_archived_parser',proof=proof))
  path=H/'static_traces'/e['run']/'traces.jsonl';rr=list(map(json.loads,path.read_text().splitlines()))
  for tr in rr:
   if str(tr['dialog_id'])==str(e['did']) and tr['turn_id']==e['tid']:tr.update(pred_sql=new,original_pred_sql=e['pred'],correction_origin='pre_snap_reconstructed_archived_parser',history_regenerated=False)
  path.write_text(''.join(json.dumps(tr,ensure_ascii=False)+'\n' for tr in rr))
 resolved.append(dict(**e,pre_snap_reconstructed=pre,new_sql=new,method='archived parser solely to reproduce historical pre-snap input; not a new repair'))
(H/'source_reconstruction_resolved.json').write_text(json.dumps(resolved,ensure_ascii=False,indent=2)+'\n');(H/'value_changes.json').write_text(json.dumps(events,ensure_ascii=False,indent=2)+'\n');print('Resolved',len(resolved),'historical pre-snap inputs; total changes',len(events))
