"""Offline full first-turn census after completed evaluation; never generation input."""
import json,pickle
from pathlib import Path
H=Path(__file__).resolve().parent
report=json.loads((H/'report_sparc.json').read_text())['datasets']['sparc']['normal']
cache=pickle.loads((H/'candidate_cache.pkl').read_bytes())
meta={str(t['did']):t for t in map(json.loads,(H.parent/'e367_pool_reflection/census.jsonl').read_text().splitlines()) if t['dataset']=='sparc' and int(t['tid'])==0}
dialogs=list(map(json.loads,(H/'dialogs_sparc.jsonl').read_text().splitlines()));rows=[]
for d in sorted(dialogs,key=lambda d:int(d['did'])):
 t=meta[d['did']];arms={}
 for name,a in d['turns'][0]['arms'].items():
  packet=cache[('sparc',a['committed_sql'],t['gold'],t['db'])]['value']
  arms[name]=dict(raw_sql=a['committed_sql'],submitted_sql=packet['sql'],labels=packet['labels'][packet['sql']]['normal'],state=a['response'],selected_new_first=any(str(c['did'])==d['did'] and int(c['tid'])==0 for c in report['pools'][name+'_add8']['selected_novel']))
 rows.append(dict(did=d['did'],db=d['db'],question=t['q'],gold=t['gold'],old_pool_first_all_wrong=t['all_wrong'],arms=arms))
assert len(rows)==420 and sum(r['old_pool_first_all_wrong'] for r in rows)==39
(H/'first_turn_audit.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n')
(H/'first39_audit.json').write_text(json.dumps([r for r in rows if r['old_pool_first_all_wrong']],ensure_ascii=False,indent=2)+'\n')
print('Audited all 420 first turns, including 39 original pool-all-wrong cases. Semantic validity still requires review of actual novel answers.')
