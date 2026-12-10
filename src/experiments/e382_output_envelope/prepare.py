import collections,hashlib,json,shutil,sqlite3,tempfile
from pathlib import Path
from envelope import candidate_without_envelope,validated_unwrap
H=Path(__file__).resolve().parent;R=H.parents[2];P=H.parent/'e381_bound_query_state'
# Format safety tests, including literal/comment tokens and malformed predicates.
with tempfile.TemporaryDirectory() as tmp:
 db=Path(tmp)/'test.sqlite';c=sqlite3.connect(db);c.execute('CREATE TABLE t(id INTEGER)');c.close()
 assert validated_unwrap('SELECT id FROM t;</query>',db)=='SELECT id FROM t'
 for x in ["SELECT '</query>' FROM t",'SELECT id FROM t -- </query>','SELECT id FROM t /* </query>','SELECT id FROM t WHERE id IN (SELECT;</query>','SELECT id FROM t; DELETE FROM t;</query>','SELECT id FROM t WHERE </query>']:
  assert validated_unwrap(x,db) is None,x
stats={};events=[];rows=list(map(json.loads,(P/'dialogs_sparc.jsonl').read_text().splitlines()));assert len(rows)==420
for d in rows:
 for t in d['turns']:
  for name,a in t['arms'].items():
   cs=stats.setdefault(name,collections.Counter());cs['turns']+=1
   if a['committed_sql']:continue
   raw=a['response'].rsplit('\nSQL: ',1)[-1];candidate=candidate_without_envelope(raw)
   if candidate is None:continue
   cs['triggered']+=1;new=validated_unwrap(raw,R/f"data/sparc/database/{d['db']}/{d['db']}.sqlite")
   events.append(dict(did=d['did'],tid=t['tid'],db=d['db'],arm=name,raw=raw,repaired=new))
   if new:
    cs['repaired']+=1;cs['first_repaired']+=t['tid']==0;a['original_committed_sql']=a['committed_sql'];a['committed_sql']=new
   else:cs['rejected_invalid_body']+=1
(H/'dialogs_sparc.jsonl').write_text(''.join(json.dumps(d,ensure_ascii=False)+'\n' for d in rows))
(H/'status_sparc.json').write_text(json.dumps(dict(state='complete',dataset='sparc',definition='static output repair; original predicted histories retained',complete_dialogues=420,total_dialogues=420,completed_chain_turns=4932),indent=2)+'\n')
(H/'repair_audit.json').write_text(json.dumps(dict(stats=stats,events=events,format_safety_tests_passed=True),ensure_ascii=False,indent=2)+'\n')
for n in ['candidate_cache.pkl','em_cache.pkl']:shutil.copy2(P/n,H/n)
s=(P/'evaluate.py').read_text();(H/'evaluate.py').write_text(s)
files=[H/'envelope.py',H/'prepare.py',H/'evaluate.py',H/'PREREG.md',P/'dialogs_sparc.jsonl']
(H/'manifest.json').write_text(json.dumps(dict(files={str(p.relative_to(R)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}),indent=2)+'\n')
print(json.dumps(stats,indent=2))
