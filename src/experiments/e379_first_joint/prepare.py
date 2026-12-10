import json,sqlite3,hashlib,shutil
from pathlib import Path
import yaml
H=Path(__file__).resolve().parent;R=H.parents[2]
def main():
 from mtsql.data.loader import load_dialogues
 from mtsql.planning.transition import _dk
 import sqlglot
 from sqlglot import exp
 raw=load_dialogues('sparc','train')
 # Individually reviewed from question/reference: avoid ambiguous grouping,
 # unspecified extra projection, wrong first/last name, invalid SQL, date arithmetic.
 proofs={71:'distinct classroom buildings maps to distinct building',156:'department codes filtered by the explicitly named Accounting department',238:'all room information with decor modern',275:'distinct allergy names from allergy type table',368:'first names of employees only',508:'project name and hours explicitly requested',577:'mean market_rate of furniture',587:'count drivers',652:'performance dates only',704:'league name binds League.name; country FK joins Country for country name',714:'count distinct product identities in products',821:'medicine id with exact medicine name Amisulpride',862:'account ids only',913:'count cities',928:'count branches',966:'captain names and ages',982:'stadium names',1013:'artist names ending b maps to LIKE %b',1073:'average phone price',284:'count allergy rows per allergytype, also output allergytype',548:'most frequent product category by row count',595:'count school identities absent from school_bus relation',659:'locations and number of performances per location',771:'wines per year, output count and year',819:'cities per county, output county and count',826:'interaction types ordered by their frequencies descending',958:'country and count of perpetrators per country',979:'ship ids absent from captain relation',1139:'company with largest model count and the count explicitly requested'}
 drop=set(json.loads((R/'src/experiments/e378_scope_compiler/demo_drop_union.json').read_text()));bank=[];excluded=[]
 for i,proof in proofs.items():
  d=raw[i];t=d['interaction'][0]
  if _dk(t['utterance'],t['query']) in drop:excluded.append(i);continue
  db=d['database_id'];tree=sqlglot.parse_one(t['query'],read='sqlite');tables={n.name.lower() for n in tree.find_all(exp.Table)}
  con=sqlite3.connect(f'file:{R}/data/sparc/database/{db}/{db}.sqlite?mode=ro',uri=True)
  try:
   ddl=[s for name,s in con.execute("SELECT name,sql FROM sqlite_master WHERE type='table' AND sql IS NOT NULL") if name.lower() in tables]
   assert len(ddl)==len(tables);con.execute(t['query']).fetchmany(1)
  finally:con.close()
  bank.append(dict(case_id=f'sparc_train_{i}_0',source_dataset='sparc',source_di=i,source_tid=0,db=db,q=t['utterance'],gold=t['query'],schema=ddl,review=proof,reviewer='Codex assistant; not independent human gold annotation'))
 (H/'bank_first.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in bank))
 P=R/'src/experiments/e378_scope_compiler'
 for n in ['bank_rw.jsonl','bank_vectors.npy','resource_audit.json','bank_manifest.json','bank_positive.jsonl','bank_single.jsonl','bank_pool.jsonl','demo_drop_union.json','pool_input_sparc.jsonl','pool_input_cosql.jsonl']:shutil.copyfile(P/n,H/n)
 shutil.copyfile(R/'src/experiments/e373_grounded_constraints/base_bank_reviewed.jsonl',H/'base_bank_reviewed.jsonl')
 for ds in ['sparc','cosql']:
  c=yaml.safe_load((R/f'src/experiments/e370_clause_contrast/cfg_{ds}.yaml').read_text());c.update(run_name='e379_'+ds,max_tokens=4000,lesson_bank=str((H/'base_bank_reviewed.jsonl').relative_to(R)),demo_drop=str((H/'demo_drop_union.json').relative_to(R)))
  (H/f'cfg_{ds}.yaml').write_text(yaml.safe_dump(c,sort_keys=False))
  c6=yaml.safe_load((P/f'cfg_{ds}.yaml').read_text());c6.update(run_name='e379_p6_'+ds,chainrw_rwdemos=str((H/'bank_rw.jsonl').relative_to(R)),demo_drop=c['demo_drop']);(H/f'cfg_p6_{ds}.yaml').write_text(yaml.safe_dump(c6,sort_keys=False))
 review=dict(approved_for_trial=True,cases=len(bank),excluded_by_prior_quarantine=excluded,files={n:hashlib.sha256((H/n).read_bytes()).hexdigest() for n in ['bank_first.jsonl','base_bank_reviewed.jsonl']},original_training_gold_unchanged=True)
 (H/'first_resource_review.json').write_text(json.dumps(review,indent=2)+'\n');print(review)
if __name__=='__main__':main()
