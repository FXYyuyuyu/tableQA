"""Schema/evidence audit; never interprets structural issues as SQL accuracy labels."""
import collections,json,re
from pathlib import Path
H=Path(__file__).resolve().parents[1];R=H.parents[2]
schema={}
for s in json.loads((R/'data/sparc/tables.json').read_text()):
 names=s['table_names_original'];tables={t.lower():set() for t in names}
 for i,c in s['column_names_original']:
  if i>=0:tables[names[i].lower()].add(c.lower())
 schema[s['db_id']]=tables
rows=list(map(json.loads,(H/'dialogs_sparc.jsonl').read_text().splitlines()));issues=[];counts=collections.Counter();turns=set()
for d in rows:
 prev=[]
 for t in d['turns']:
  a=t['arms']['bound_state'];plan=json.loads(a['response'].splitlines()[0][7:]);questions=prev+[a['question']];sid=(d['did'],t['tid']);counts['state_turns']+=1
  def issue(kind,detail):
   issues.append(dict(did=d['did'],tid=t['tid'],db=d['db'],kind=kind,detail=detail,question=a['question']));turns.add(sid);counts[kind]+=1
  for table in plan['population']['tables']:
   counts['population_table_bindings']+=1
   if table.lower() not in schema[d['db']]:issue('unknown_population_table',table)
  for key in ['relations','filters','outputs','grouping','ordering']:
   for c in plan[key]:
    counts['evidence_components']+=1
    if not c['evidence']:issue('missing_evidence',key)
    elif not any(c['evidence'] in q for q in questions):issue('nonverbatim_evidence',dict(component=key,evidence=c['evidence']))
    for raw in c['bindings']:
     counts['column_bindings']+=1
     b=raw.replace('`','').replace('"','').replace('[','').replace(']','');parts=b.split('.')
     if len(parts)!=2 or any(re.search(r'[()\s]',p) for p in parts):issue('unsupported_binding_notation',raw);continue
     table,col=map(str.lower,parts)
     if table not in schema[d['db']]:issue('unknown_binding_table',raw)
     elif col!='*' and col not in schema[d['db']][table]:issue('unknown_binding_column',raw)
  prev.append(a['question'])
out=dict(complete_dialogues=len(rows),counts=dict(counts),turns_with_any_diagnostic=len(turns),definition='Structural checks only, not correctness labels; nonverbatim evidence may be a valid paraphrase.',issues=issues)
(H/'analysis/state_contract_audit.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({k:v for k,v in out.items() if k!='issues'},ensure_ascii=False));print(json.dumps(issues[:8],ensure_ascii=False))
