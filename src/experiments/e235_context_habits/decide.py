#!/usr/bin/env python3
"""e235 追问"逐轮决定"能否从问句读出:三个决定 D2 缩小类投影是否不变 / D3 属性类投影是否被替换 / D5 what-about 是否替换一个条件。
在 train gold 上训练 logistic(追问词元 1-2 元 + 上一轮投影形态),在 dev gold 上测准确率;与 e055fp 模型自身决定(上一轮本链答对的轮)对 gold 的一致率比较。"""
import json, os, re, sys
import numpy as np
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e221_follow_lesson', 'src/experiments/e235_context_habits']
from mtsql.common import bootstrap_paths; bootstrap_paths()
from mtsql.data.loader import load_dialogues
from diag import comps, labels
from habits import star
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression

NARROW = re.compile(r'\b(of those|of these|of them|which of|among|of the above)\b'); ATTR = re.compile(r"\b(what (are|is) (their|its|the)|show (their|me their)|(what|how) about their|list their)\b")
WA = re.compile(r'\b(what|how) about\b')
def decisions(prev, cur, q):
    P, C = comps(prev), comps(cur); ql = ' ' + q.lower() + ' '; out = {}
    if not (P and C): return out
    if NARROW.search(ql): out['D2 缩小类投影不变'] = P['SEL'] == C['SEL']
    if ATTR.search(ql): out['D3 属性类投影替换'] = P['SEL'] != C['SEL'] and not (P['SEL'] <= C['SEL'])
    if WA.search(ql) and P['WHERE']: out['D5 what-about 替换一个条件'] = len(P['WHERE']) == len(C['WHERE']) and P['WHERE'] != C['WHERE']
    return out
def feat(prev, q): P = comps(prev) or {}; return q.lower() + f' __nsel{min(len(P.get("SEL", ())), 3)} __star{int(bool(star(prev)))} __where{min(len(P.get("WHERE", ())), 2)}'
def data(split):
    X, Y = [], []
    for d in load_dialogues('sparc', split):
        it = d['interaction']
        for j in range(1, len(it)):
            for k, v in decisions(it[j - 1]['query'], it[j]['query'], it[j]['utterance']).items(): X.append((k, feat(it[j - 1]['query'], it[j]['utterance']))); Y.append(v)
    return X, Y
Xt, Yt = data('train'); Xd, Yd = data('dev')
# 模型自身决定(dev e215d,上一轮本链答对;决定按本链上一轮 → 本轮计算,与 gold 决定比较)
la, _ = labels('dev')
T = {(str(t['dialog_id']), int(t['turn_id'])): t for t in map(json.loads, open('src/runs/e215d_e055fp_lessonfirst/traces.jsonl'))}
mod = {}
for (d, j), t in T.items():
    if j == 0 or not la((d, j - 1)): continue
    g = decisions(t['gold'] and T[(d, j - 1)]['gold'], t['gold'], t['question']); m = decisions(T[(d, j - 1)]['pred_sql'], t['pred_sql'], t['question'])
    for k in g:
        if k in m: mod.setdefault(k, []).append(g[k] == m[k])
for k in sorted({x[0] for x in Xt}):
    it = [i for i, x in enumerate(Xt) if x[0] == k]; idd = [i for i, x in enumerate(Xd) if x[0] == k]
    cv = CountVectorizer(ngram_range=(1, 2), min_df=3, token_pattern=r'[a-z_0-9]+'); A = cv.fit_transform([Xt[i][1] for i in it])
    clf = LogisticRegression(C=0.5, max_iter=2000).fit(A, [Yt[i] for i in it])
    pd = clf.predict(cv.transform([Xd[i][1] for i in idd])); yd = np.array([Yd[i] for i in idd])
    base = max(np.mean(yd), 1 - np.mean(yd)); acc = np.mean(pd == yd)
    m = mod.get(k, [])
    print(f'{k:<26} train {len(it)} / dev {len(idd)};dev 多数类基线 {100*base:.1f}%  问句分类器 {100*acc:.1f}%  模型自身决定与 gold 一致 {100*np.mean(m):.1f}%(n={len(m)})')
