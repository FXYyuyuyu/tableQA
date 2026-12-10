"""All baseline traces, source-aware deterministic value repair; no gold decisions."""
import collections,copy,importlib.util,json,sys
from pathlib import Path
import sqlglot
from sqlglot.optimizer.normalize_identifiers import normalize_identifiers
H=Path(__file__).resolve().parent;R=H.parents[2];sys.path.insert(0,str(R/'src'))
from audit import RUNS,final_sql
from mtsql.schema.scoped_values import snap_with_evidence
spec=importlib.util.spec_from_file_location('legacy_values',H/'legacy_value_index.py');L=importlib.util.module_from_spec(spec);spec.loader.exec_module(L)
def canon(sql):
 try:
  ts=sqlglot.parse(sql,read='sqlite')
  if len(ts)!=1 or ts[0] is None:return None
  return normalize_identifiers(ts[0],dialect='sqlite').sql(dialect='sqlite')
 except (sqlglot.errors.SqlglotError,ValueError):return None

def main():
 events=[];unreconstructed=[];stats=[]
 for (ds,split),runs in RUNS.items():
  for slot,run in enumerate(runs):
   rows=list(map(json.loads,(R/'src/runs'/run/'traces.jsonl').read_text().splitlines()));counts=collections.Counter();newrows=[]
   for x in rows:
    pred=x.get('pred_sql') or '';raw=final_sql(x.get('response',''));db=R/f"data/{ds}/database/{x['db_id']}/{x['db_id']}.sqlite"
    if not db.exists():db=R/f"data/sparc/database/{x['db_id']}/{x['db_id']}.sqlite"
    source=pred;origin='committed_sql'
    if x.get('value_snapped') and raw:
     legacy=L.snap_literals(raw,L.build_value_map(str(db)))
     if canon(legacy) is not None and canon(legacy)==canon(pred):source=raw;origin='pre_snap_reconstructed'
     else:unreconstructed.append(dict(dataset=ds,split=split,run=run,did=x['dialog_id'],tid=x['turn_id'],raw=raw,legacy=legacy,pred=pred))
    new,proof=snap_with_evidence(source,db)
    if canon(new)==canon(pred):new=pred
    counts['turns']+=1
    y=copy.deepcopy(x)
    if new!=pred:
     counts['changed']+=1;counts['changed_first']+=int(x['turn_id']==0)
     e=dict(dataset=ds,split=split,run=run,slot=slot,did=str(x['dialog_id']),tid=x['turn_id'],db=x['db_id'],q=x['question'],gold=x['gold'],before=pred,source=source,after=new,origin=origin,proof=proof);events.append(e)
     y.update(pred_sql=new,original_pred_sql=pred,correction_origin=origin,history_regenerated=False)
    newrows.append(y)
   folder=H/'static_traces'/run;folder.mkdir(parents=True,exist_ok=True);(folder/'traces.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in newrows));stats.append(dict(dataset=ds,split=split,slot=slot,run=run,counts=dict(counts)));print(ds,split,slot,dict(counts),flush=True)
 (H/'value_changes.json').write_text(json.dumps(events,ensure_ascii=False,indent=2)+'\n');(H/'value_census.json').write_text(json.dumps(dict(runs=stats,unreconstructed=unreconstructed),ensure_ascii=False,indent=2)+'\n')
if __name__=='__main__':main()
