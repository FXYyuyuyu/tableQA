import hashlib,json,sqlite3,time
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]

def bounded(con,sql):
 start=time.monotonic();con.set_progress_handler(lambda:int(time.monotonic()-start>5),1000)
 try:
  rows=con.execute(sql).fetchmany(5001);assert len(rows)<=5000;return rows
 finally:con.set_progress_handler(None,0)

def main():
 census=list(map(json.loads,(R/'src/experiments/e367_pool_reflection/census.jsonl').read_text().splitlines()));lookup={(x['dataset'],x['did'],x['tid']):x for x in census}
 specs=[('145',1,'relational_nonexistence',['steered by captains with the Midshipman rank','Which are not?'],'Return ship IDs for which no Midshipman captain exists; evaluate negation over the ship-to-captain relation, including ships with no matching captain.','A non-Midshipman captain row does not prove that the same ship has no Midshipman captain.','CREATE TABLE ship(Ship_ID int PRIMARY KEY);CREATE TABLE captain(Ship_ID int,Rank text);INSERT INTO ship VALUES(1),(2);INSERT INTO captain VALUES(1,\'Midshipman\'),(1,\'Lieutenant\');'),('315',1,'per_entity_extremum',['name of all the reviewers','least rating stars they ever gave'],'Compute the minimum rating separately for each reviewer represented in Rating; bind the group to rID, rather than taking a single global minimum.','MIN(stars) without grouping collapses all reviewers into one global answer.','CREATE TABLE Rating(rID int,stars int);INSERT INTO Rating VALUES(1,2),(1,5),(2,4),(2,5);'),('394',2,'specified_relation_witnesses',['both successful and failure event details'],'A service-type category must have a Success event witness and a Fail event witness; extra event-detail categories do not invalidate satisfying both.','COUNT(DISTINCT Event_Details)=2 checks cardinality, not membership of the two explicitly required categories.','CREATE TABLE services(Service_ID int,Service_Type_Code text);CREATE TABLE events(Service_ID int,Event_Details text);INSERT INTO services VALUES(1,\'A\'),(2,\'B\');INSERT INTO events VALUES(1,\'Success\'),(1,\'Pending\'),(2,\'Success\'),(2,\'Fail\'),(2,\'Pending\');')]
 out=[]
 from mtsql.planning.transition import _dk
 drop=set(json.loads((R/'src/experiments/e373_grounded_constraints/demo_drop_union.json').read_text()))
 for did,tid,family,quotes,positive,violation,fixture in specs:
  x=lookup[('sparc',did,tid)];assert not x['winner_ok'] and x['n_wrong']>=4 and _dk(x['q'],x['gold']) not in drop;assert all(any(q in text for text in x['previous_questions']+[x['q']]) for q in quotes)
  con=sqlite3.connect(f'file:{R}/data/sparc/database/{x["db"]}/{x["db"]}.sqlite?mode=ro',uri=True)
  try:ddl=[s for (s,) in con.execute("SELECT sql FROM sqlite_master WHERE type='table' AND sql IS NOT NULL")];reference=bounded(con,x['gold']);wrong=bounded(con,x['winner'])
  finally:con.close()
  mem=sqlite3.connect(':memory:');mem.executescript(fixture)
  try:a=bounded(mem,x['gold']);b=bounded(mem,x['winner']);assert sorted(a)!=sorted(b)
  finally:mem.close()
  out.append(dict(case_id=hashlib.sha256(json.dumps(['sparc',did,tid]).encode()).hexdigest()[:16],source_dataset='sparc',did=did,tid=tid,db=x['db'],source_family=family,previous_questions=x['previous_questions'],q=x['q'],gold=x['gold'],wrong_sql=x['winner'],schema=ddl,question_evidence=quotes,required_constraint=positive,specific_violation=violation,source_original_results=dict(reference=reference,wrong=wrong),counterexample=dict(sqlite_setup=fixture,reference_result=a,wrong_result=b),reviewer='Codex assistant; not independent human annotation',active_in_e373=False))
 (H/'verified_sources.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in out));(H/'resource_review.json').write_text(json.dumps(dict(approved_for_separate_trial=True,source_count=len(out),families=[x['source_family'] for x in out],new_candidate_scores_seen=False,benchmark_changed=False,currently_active=False,files={str(p.relative_to(R)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [H/'PREREG.md',H/'prepare.py',H/'verified_sources.jsonl']}),ensure_ascii=False,indent=2)+'\n')
 print(json.dumps({x['source_family']:dict(original_reference_rows=len(x['source_original_results']['reference']),original_wrong_rows=len(x['source_original_results']['wrong']),counterexample_reference=x['counterexample']['reference_result'],counterexample_wrong=x['counterexample']['wrong_result']) for x in out}))
if __name__=='__main__':main()
