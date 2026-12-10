#!/usr/bin/env python3
"""e162-B:用全部 train 轮训练期望形状分类器(与 j5.py 同特征 / 同标签),给 dev 每轮打 8 类概率 → dev_shape_probs.json。
dev 库与 train 不重叠;gold 只用于 train 标签。"""
import json, os, sys
import numpy as np
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = ['src/experiments/e149_oracle_anatomy', 'src/experiments/e162_shape_select']
import anatomy as A
from transform_probe import run
from j5 import LABS, label
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from mtsql.data.loader import load_dialogues


def rows_of(D):
    X = []
    for d in D:
        prev = ''
        for j, t in enumerate(d['interaction']):
            X.append(dict(j=j, db=d['database_id'], q=t['utterance'], prev=prev, gold=t['query'])); prev = t['utterance']
    return X


def feats(vec, rows, fit=False):
    cur = [r['q'].lower() for r in rows]; pr = [r['prev'].lower() for r in rows]
    a = vec[0].fit_transform(cur) if fit else vec[0].transform(cur)
    b = vec[1].fit_transform(pr) if fit else vec[1].transform(pr)
    num = csr_matrix(np.array([[r['j'] == 0, r['j'] == 1, r['j'] >= 2] for r in rows], float))
    return hstack([a, b * 0.5, num]).tocsr()


X = rows_of(load_dialogues('sparc', 'train'))
with ProcessPoolExecutor(max_workers=20) as ex: GR = dict(ex.map(run, sorted({(x['gold'], x['db']) for x in X}), chunksize=64))
y = [label(x['gold'], GR[(x['gold'], x['db'])]) for x in X]
idx = [i for i, v in enumerate(y) if v is not None]
vec = (TfidfVectorizer(ngram_range=(1, 3), min_df=2, sublinear_tf=True), TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True))
clf = LogisticRegression(max_iter=3000, C=2.0).fit(feats(vec, [X[i] for i in idx], fit=True), [LABS.index(y[i]) for i in idx])
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
Dv = load_dialogues('sparc', 'dev')
Xd = [dict(j=r['turn_id'], db=r['db_id'], q=r['question'], prev=Dv[int(r['dialog_id'])]['interaction'][r['turn_id'] - 1]['utterance'] if r['turn_id'] else '') for r in R]
P = clf.predict_proba(feats(vec, Xd)); full = np.full((len(Xd), len(LABS)), 1e-6); full[:, clf.classes_] = P
json.dump({'labels': LABS, 'probs': full.tolist()}, open('src/experiments/e162_shape_select/dev_shape_probs.json', 'w'))
# dev 上分类器本身的准确率(描述性)
with ProcessPoolExecutor(max_workers=20) as ex: DR = dict(ex.map(run, sorted({(r['gold'], r['db_id']) for r in R}), chunksize=32))
yd = [label(r['gold'], DR[(r['gold'], r['db_id'])]) for r in R]
ii = [i for i, v in enumerate(yd) if v is not None]
print(f'dev 形状分类准确率(描述性){100*np.mean([full[i].argmax() == LABS.index(yd[i]) for i in ii]):.1f}%;写出 dev_shape_probs.json')
