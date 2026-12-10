#!/usr/bin/env python3
"""e177 dev 对照:A3 vs A4 追问错轮分类、排序/HAVING 专用聚合残留、同错率与带内正确率。"""
import json, os, sys
import numpy as np
from collections import Counter
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e164_flip_band', 'src/experiments/e147_train_mirror',
                'src/experiments/e176_op_first', 'src/experiments/e177_a3_followup', 'src/experiments/e163_first_error', 'src/experiments/e158_calibration_hints']
import anatomy as A
import flip_band as F
from diag import classify
from j5_agg import drop_having_agg
from h1_rule import rewrite as h1

V = {'A3': 'e176d_opfirst_a3', 'A4': 'e177d_opfirst_a4'}
F.VARIANTS = {v: ('x', 'e057首轮池', rn) for v, rn in V.items()}
keys, OK, SIG, FORM, _ = F.load_dev()
_, META, SQL, _ = A.load('dev')
CH = json.load(open('src/experiments/reserve_pool/chan_eval.json'))
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl')]
t_of = {(str(r['dialog_id']), r['turn_id']): t for t, r in enumerate(R)}
S = {v: {k: CH[rn]['sql'].get(str(t_of[k]), '') or '' for k in keys} for v, rn in V.items()}
S['e055首轮池'] = {k: SQL[('e055首轮池', k)] for k in keys}
uk = [k for k in keys if k[1] > 0]
cats = ['级联(上一轮已错)', '操作(成分集合不同)', '表', '列·只差投影', '列·条件/分组/排序列', '取值', '其他(同结构同对象)', '无法解析']
for n in ('A3', 'A4', 'e055首轮池'):
    c = Counter(classify(S[n][k], META[k]['gold'], OK[(n, (k[0], k[1] - 1))]) for k in uk if not OK[(n, k)])
    extra = sum(bool(h1(S[n][k], '', False) or drop_having_agg(S[n][k])) for k in uk)
    print(f'{n:<12} 追问 {100*np.mean([OK[(n,k)] for k in uk]):.2f};错轮 ' + ' '.join(f'{x[:6]}{c[x]}' for x in cats)
          + f';SELECT 含排序/HAVING 专用聚合 {extra}')
B = set()
for k in keys:
    c = Counter(SIG[(n, k)] for n in A.NM if SIG[(n, k)] is not None).most_common(2)
    if len(c) >= 2 and c[0][1] - c[1][1] <= 1: B.add(k)


def co(a):
    v = []
    for b in A.NM:
        ks = [k for k in keys if not OK[(a, k)] and not OK[(b, k)]]
        v.append(100 * sum(SIG[(a, k)] is not None and SIG[(a, k)] == SIG[(b, k)] for k in ks) / max(len(ks), 1))
    return np.mean(v)


for n in ('A3', 'A4'):
    print(f'{n}:带内 {100*np.mean([OK[(n, k)] for k in B]):.1f};与 8 链平均同错率 {co(n):.1f}')
