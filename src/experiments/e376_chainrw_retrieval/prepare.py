import hashlib,json,shutil
from pathlib import Path
import yaml
H=Path(__file__).resolve().parent;R=H.parents[2]

def main():
 from mtsql.planning.transition import _dk
 source=R/'src/experiments/e142_hard_rewrite/bank_v2.jsonl'
 drop=set(json.loads((R/'src/experiments/e373_grounded_constraints/demo_drop_union.json').read_text()))
 rows=list(map(json.loads,source.read_text().splitlines()));kept=[];excluded=[]
 for i,r in enumerate(rows):
  why=[]
  if _dk(r['cur_q'],r['gold']) in drop:why.append('quarantined_current')
  if _dk(r['prev_q'],r['prev_sql']) in drop:why.append('quarantined_previous')
  if r['db']=='hospital_1':why.append('hospital_source_semantics_unreviewed')
  if why:excluded.append(dict(source_row=i,reasons=why,row=r))
  else:kept.append(dict(r,source_row=i))
 (H/'bank_rw.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in kept))
 (H/'excluded_resources.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in excluded))
 P=R/'src/experiments/e370_clause_contrast'
 for name in ['bank_positive.jsonl','bank_single.jsonl','bank_pool.jsonl','pool_input_sparc.jsonl','pool_input_cosql.jsonl']:
  shutil.copyfile(P/name,H/name)
 (H/'bank_manifest.json').write_text(json.dumps(dict(approved=True,kind='unused_loader_compatibility_only',files={name:hashlib.sha256((H/name).read_bytes()).hexdigest() for name in ['bank_positive.jsonl','bank_single.jsonl','bank_pool.jsonl']}),indent=2)+'\n')
 shutil.copyfile(R/'src/experiments/e373_grounded_constraints/demo_drop_union.json',H/'demo_drop_union.json')
 # Copied clause banks are loader compatibility only; never injected in this study.
 for ds in ['sparc','cosql']:
  cfg=yaml.safe_load((P/f'cfg_{ds}.yaml').read_text());cfg.update(run_name='e376_'+ds,gen_mode='chainrw',chainrw_prev_sql=True,chainrw_rwdemos=str((H/'bank_rw.jsonl').relative_to(R)),transition_k=4,max_tokens=4000,lesson_bank='',demo_drop=str((H/'demo_drop_union.json').relative_to(R)),transition_formbonus=0.,transition_turnaware=False)
  (H/f'cfg_{ds}.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False))
 from sentence_transformers import SentenceTransformer
 import numpy as np
 model=SentenceTransformer('/data/fxy/models/bge-base-en-v1.5',device='cpu',local_files_only=True)
 vectors=model.encode([r['prev_q']+' [SEP] '+r['cur_q'] for r in kept],normalize_embeddings=True,batch_size=32,show_progress_bar=True)
 np.save(H/'bank_vectors.npy',vectors)
 report=dict(original=len(rows),retained=len(kept),excluded=len(excluded),fully_semantically_reviewed=False,source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [H/'bank_rw.jsonl',H/'bank_vectors.npy',H/'demo_drop_union.json']})
 (H/'resource_audit.json').write_text(json.dumps(report,indent=2)+'\n');print(report)
if __name__=='__main__':main()
