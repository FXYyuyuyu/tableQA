"""After full completion: paired single-chain trajectories and exact first-state checks."""
import collections,json,pickle
from pathlib import Path
H=Path(__file__).resolve().parents[1]
status=json.loads((H/'status_sparc.json').read_text());assert status['state']=='complete'
rows=list(map(json.loads,(H/'dialogs_sparc.jsonl').read_text().splitlines()));assert len(rows)==420
meta={(str(t['did']),int(t['tid'])):t for t in map(json.loads,(H.parent/'e367_pool_reflection/census.jsonl').read_text().splitlines()) if t['dataset']=='sparc'}
cache=pickle.loads((H/'candidate_cache.pkl').read_bytes());modes=['p6_control','rewrite2','bound_first','bound_state'];flags={m:{} for m in modes};contexts={}
for d in rows:
 first=d['turns'][0]['arms'];assert first['bound_first']['response']==first['bound_state']['response'] and first['bound_first']['committed_sql']==first['bound_state']['committed_sql']
 for t in d['turns']:
  key=(d['did'],t['tid']);gold=meta[key]['gold'];contexts[key]=t
  for m in modes:
   a=t['arms'][m];p=cache[('sparc',a['committed_sql'],gold,d['db'])];assert not p['error'];p=p['value'];flags[m][key]=bool(p['labels'][p['sql']]['normal']['ts'])
results={}
for left,right in [('p6_control','bound_first'),('p6_control','bound_state'),('rewrite2','bound_state'),('bound_first','bound_state')]:
 a,b=flags[left],flags[right];win=[k for k in a if b[k] and not a[k]];loss=[k for k in a if a[k] and not b[k]];ad={d['did']:all(a[d['did'],t['tid']] for t in d['turns']) for d in rows};bd={d['did']:all(b[d['did'],t['tid']] for t in d['turns']) for d in rows}
 results[left+'->'+right]=dict(turn_wins=win,turn_losses=loss,dialogue_wins=[d for d in ad if bd[d] and not ad[d]],dialogue_losses=[d for d in ad if ad[d] and not bd[d]],first_wins=sum(k[1]==0 for k in win),first_losses=sum(k[1]==0 for k in loss),follow_wins=sum(k[1]>0 for k in win),follow_losses=sum(k[1]>0 for k in loss))
(H/'analysis/paired_audit.json').write_text(json.dumps(dict(first_pair_identical_dialogues=420,pairs=results),indent=2)+'\n')
print(json.dumps({k:{z:len(v) if isinstance(v,list) else v for z,v in x.items()} for k,x in results.items()},indent=2))
