import hashlib,importlib.util,json,sqlite3,sys
from pathlib import Path
import sqlglot,yaml
from sqlglot import exp
H=Path(__file__).resolve().parent;R=H.parents[2];P=R/'src/experiments/e370_clause_contrast';A=R/'src/experiments/e372_retrieval_audit'
sys.path[:0]=[str(R/'src'),str(H)]
from constraints import CONSTRAINTS

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 src={x['case_id']:x for x in map(json.loads,(R/'src/experiments/e368_grounded_reflection/source_vetted/source_cases.jsonl').read_text().splitlines())};assert set(src)==set(CONSTRAINTS)
 rows=[]
 for old in map(json.loads,(P/'bank_single.jsonl').read_text().splitlines()):
  c=src[old['case_id']];quotes,positive,negative,guard=CONSTRAINTS[c['case_id']];assert all(any(q in s for s in c['previous_questions']+[c['q']]) for q in quotes),(c['case_id'],quotes)
  tables={n.name.lower() for sql in [c['gold'],c['winner']] for n in sqlglot.parse_one(sql,read='sqlite').find_all(exp.Table)}
  con=sqlite3.connect(f'file:{R}/data/sparc/database/{c["db"]}/{c["db"]}.sqlite?mode=ro',uri=True)
  try:ddl=[s for name,s in con.execute("SELECT name,sql FROM sqlite_master WHERE type='table' AND sql IS NOT NULL") if name.lower() in tables]
  finally:con.close()
  assert len(ddl)==len(tables),(c['case_id'],tables)
  teaching=dict(source_previous_questions=c['previous_questions'],source_question=c['q'],source_schema=ddl,derivation=dict(question_evidence=quotes,required_query_constraint=positive),positive_reference_sql=c['gold'],negative_query=c['winner'],specific_constraint_violation=negative,transfer_boundary=guard)
  row=dict(old);row['rendered_example']='\nReviewed positive-supervision example from a different database. Derive the correct requirement from evidence and schema before comparing the negative SQL. Transfer only a constraint justified in the new task.\n'+json.dumps(teaching,ensure_ascii=False)+'\n';row['representation']='question_schema_positive_constraints';rows.append(row)
 (H/'bank_grounded.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rows))
 for name in ['bank_positive.jsonl','bank_single.jsonl','bank_pool.jsonl','base_bank_reviewed.jsonl','demo_drop_union.json','common_resource_quarantine.json']:(H/name).write_bytes((P/name).read_bytes())
 oldmanifest=json.loads((P/'bank_manifest.json').read_text());manifest=dict(oldmanifest,files={n:sha(H/n) for n in oldmanifest['files']},parent_review_sha256=oldmanifest['review_sha256'])
 review=dict(approved=True,kind='assistant_curated_question_schema_constraints',reviewer='Codex assistant, not independent human annotation',source_case_ids=sorted(src),sources_added=0,generated_free_causes_included=False)
 (H/'resource_review.json').write_text(json.dumps(review,ensure_ascii=False,indent=2)+'\n');manifest.update(review_sha256=sha(H/'resource_review.json'),wait_for=[],grounded_bank_sha256=sha(H/'bank_grounded.jsonl'));(H/'bank_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
 pairs=list(map(json.loads,(A/'blind_pairs.jsonl').read_text().splitlines()));labels={x['pair_id']:x for x in map(json.loads,(A/'relevance_labels.jsonl').read_text().splitlines())};assert len(labels)==756
 gate={x['pair_id']:dict(label=labels[x['pair_id']],payload={k:v for k,v in x.items() if k not in ['dataset','did','tid','pair_id']}) for x in pairs};(H/'relevance_cache.json').write_text(json.dumps(gate,ensure_ascii=False)+'\n')
 configs={}
 for ds in ['sparc','cosql']:
  cfg=yaml.safe_load((P/f'cfg_{ds}.yaml').read_text());cfg.update(run_name=f'e373_{ds}',n_workers=16,lesson_bank=str((H/'base_bank_reviewed.jsonl').relative_to(R)),demo_drop=str((H/'demo_drop_union.json').relative_to(R)));configs[ds]=cfg;(H/f'cfg_{ds}.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False))
  (H/f'pool_input_{ds}.jsonl').write_bytes((P/f'pool_input_{ds}.jsonl').read_bytes())
 allowed={'dataset','run_name','dialog_ids','base_url'};assert {k:v for k,v in configs['sparc'].items() if k not in allowed}=={k:v for k,v in configs['cosql'].items() if k not in allowed}
 (H/'resource_manifest.json').write_text(json.dumps(dict(configs_equal=True,source_count=len(rows),sources_added=0,files={str(p.relative_to(R)):sha(p) for p in list(H.glob('bank*.json*'))+[H/'constraints.py',H/'relevance_cache.json',H/'resource_review.json',H/'PREREG.md']}),indent=2)+'\n')
 print('Prepared18 source-grounded examples; no new generation outcomes seen')
if __name__=='__main__':main()
