"""为首轮池(训练集首轮问句)建 bge 向量索引,与 dev 缓存对齐(dev 首轮键 = ' [SEP] 问句')。"""
import json, os, sys
import numpy as np
sys.path.insert(0,'src'); sys.path.insert(0,'.')
from mtsql.common import REPO_ROOT, bootstrap_paths; bootstrap_paths()
from mtsql.planning.transition import TransitionIndex
from sentence_transformers import SentenceTransformer
idx=TransitionIndex('cosql'); pool=idx.first_turns()
qs=[e['cur_q'] for e in pool]
print(f'首轮池 {len(qs)} 条')
enc=SentenceTransformer('/data/fxy/models/bge-base-en-v1.5')
vecs=enc.encode([f' [SEP] {q}' for q in qs], batch_size=256, normalize_embeddings=True, show_progress_bar=False)
p=os.path.join(REPO_ROOT,'src','runs','_emb_first_train_cosql.npy')
np.save(p, vecs.astype('float32')); print('写出', p, vecs.shape)
