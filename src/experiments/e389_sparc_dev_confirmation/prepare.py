import json,hashlib,sys
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];P=H.parent/'e379_first_joint'
sys.path.insert(0,str(R/'src'))
from mtsql.data.loader import load_dialogues
from sentence_transformers import SentenceTransformer
import numpy as np
bank=list(map(json.loads,(P/'bank_first.jsonl').read_text().splitlines()));review=json.loads((P/'first_resource_review.json').read_text());assert review['approved_for_trial']
for name,sha in review['files'].items():assert hashlib.sha256((P/name).read_bytes()).hexdigest()==sha
model=SentenceTransformer('/data/fxy/models/bge-base-en-v1.5',device='cpu',local_files_only=True);vectors=model.encode([x['q'] for x in bank],normalize_embeddings=True,show_progress_bar=False)
def select(db,q):
 v=model.encode([q],normalize_embeddings=True,show_progress_bar=False)[0];scores=vectors@v;rank=sorted([i for i,x in enumerate(bank) if x['db']!=db],key=lambda i:(-float(scores[i]),bank[i]['case_id']));a=rank[0];b=next(i for i in rank if bank[i]['db']!=bank[a]['db']);return bank[b]['case_id']
old=list(map(json.loads,(P/'dialogs_sparc.jsonl').read_text().splitlines()))
for d in old:
 a=d['turns'][0]['arms']['p6_first'];expected=a['requests'][0]['first_example_id'];assert select(d['db'],a['question'])==expected,('retrieval drift',d['did'])
dev=load_dialogues('sparc','dev');assert len(dev)==422 and sum(len(d['interaction']) for d in dev)==1203
meta=[dict(did=str(i),db=d['database_id'],questions=[t['utterance'] for t in d['interaction']]) for i,d in enumerate(dev)];mapping={d['did']:select(d['db'],d['questions'][0]) for d in meta}
(H/'input_dialogs.jsonl').write_text(''.join(json.dumps(d,ensure_ascii=False)+'\n' for d in meta));(H/'case_map.json').write_text(json.dumps(mapping,indent=2)+'\n')
(H/'resource_preflight.json').write_text(json.dumps(dict(pass_check=True,retrieval_train_replayed=420,dev_dialogues=422,dev_turns=1203,resources=review['files'],gold_excluded_from_generation=True),indent=2)+'\n');print('PASS retrieval420 / dev422,1203')
