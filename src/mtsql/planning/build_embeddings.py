"""Offline embedding precompute for Rose-SQL C2 embedding retrieval (run in the vllm env, torch).

B-fix (from the e015 audit): elliptical follow-ups ("how many", "of those") embed to near-content-
free vectors, so raw-question retrieval matched generic phrasing, not intent. We embed the CONTEXT
PAIR "<prev question> [SEP] <cur question>" for both train transitions and dev turns, making the
key content-ful so retrieval matches on intent. Saved to npz -> pipeline does pure-numpy cosine.

Run:
    HF_ENDPOINT=https://hf-mirror.com /home/fxy/software/miniconda3/envs/vllm/bin/python \
        -m mtsql.planning.build_embeddings --dataset sparc
"""
import argparse
import json
import os

import numpy as np

from mtsql.common import REPO_ROOT
from mtsql.data.loader import load_dialogues
from mtsql.planning.transition import TransitionIndex, pair_key


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='sparc')
    ap.add_argument('--model', default='/data/fxy/models/bge-base-en-v1.5')  # local (avoid HF net)
    a = ap.parse_args()
    os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')
    from sentence_transformers import SentenceTransformer
    enc = SentenceTransformer(a.model)
    out_dir = os.path.join(REPO_ROOT, 'src', 'runs')
    os.makedirs(out_dir, exist_ok=True)

    # 1) train transitions: embed the CONTEXT PAIR (prev_q [SEP] cur_q), per-op, index-aligned
    idx = TransitionIndex(a.dataset)
    for op, items in idx.buckets.items():
        keys = [pair_key(e['prev_q'], e['cur_q']) for e in items]
        vecs = enc.encode(keys, batch_size=256, normalize_embeddings=True, show_progress_bar=True)
        np.save(os.path.join(out_dir, f'_emb_train_{a.dataset}_{op}.npy'), vecs.astype('float32'))
    print(f'train buckets embedded (context pairs): {list(idx.buckets)}')

    # 2) dev turns: {pair_key: vector}, keyed by "<prev_q> [SEP] <cur_q>" so the pipeline looks it up
    dev = load_dialogues(a.dataset, 'dev')
    keys = []
    for d in dev:
        t = d['interaction']
        for j in range(len(t)):
            prev = t[j - 1]['utterance'] if j > 0 else ''
            keys.append(pair_key(prev, t[j]['utterance']))
    uniq = sorted(set(keys))
    vecs = enc.encode(uniq, batch_size=256, normalize_embeddings=True, show_progress_bar=True)
    dev_map = {k: vecs[i].astype('float32').tolist() for i, k in enumerate(uniq)}
    json.dump(dev_map, open(os.path.join(out_dir, f'_emb_dev_{a.dataset}.json'), 'w'))
    print(f'dev turns embedded (context pairs): {len(dev_map)} unique')


if __name__ == '__main__':
    main()
