#!/usr/bin/env python3
"""e176:追问轮继承决定错(J5 定义,约 5.9pp)的来源拆解(train 镜像部署式答案,零 GPU)。
A 方向:该变没变(模型保留、gold 改)/ 该留没留(模型改、gold 保留);上一轮部署是否已错(级联)。
B 问句里有没有信息:用 SParC train 非镜像对话的 gold 训练"只看问句(+上一问)"的列继承预测器(逻辑回归,词袋 + 线索),
  在镜像追问轮上与模型决定比较;看在"模型决定错"的轮上预测器能否改对、在"模型对"的轮上会不会改坏。
C 导出列维度错轮的原文供人工审读(dissect_cases.txt)。"""
import json, os, re, sys
import numpy as np
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e163_first_error', 'src/experiments/e158_calibration_hints', 'src/experiments/e171_shape_carry']
import anatomy as A
from blocs import load
from h1_rule import rewrite as h1b
from j5 import shape
from transform_probe import canon, run
from mtsql.data.loader import load_dialogues
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from scipy.sparse import hstack, csr_matrix

CUES = {'what/how about': r'\b(what|how) about\b', 'also/as well': r'\b(also|as well|too)\b', 'instead': r'\binstead\b',
        'only/just': r'\b(only|just)\b', 'anaphor': r'\b(those|these|them|they|their|it|its|that one|this one)\b',
        'names?': r'\bnames?\b', 'how many': r'\bhow many|number of|count\b', 'show/list/give': r'\b(show|list|give|tell)\b',
        'which/who': r'\b(which|who)\b', 'what is/are': r'\bwhat (is|are|was|were)\b', 'superlative': r'\b(most|least|highest|lowest|largest|smallest|oldest|youngest)\b',
        'sort': r'\b(order|sort|sorted|ascending|descending)\b'}
def cuevec(q): return [1 if re.search(p, q, re.I) else 0 for p in CUES.values()]


def main():
    D = load_dialogues('sparc', 'train')
    mids = json.load(open('src/experiments/e147_train_mirror/mirror_ids.json')); ms = set(mids)
    # 训练集:非镜像对话的追问轮,标签 = gold 是否保留列
    X_q, X_c, y = [], [], []
    for i, d in enumerate(D):
        if i in ms: continue
        it = d['interaction']
        for j in range(1, len(it)):
            a, b = shape(it[j]['query']), shape(it[j - 1]['query'])
            if a is None or b is None: continue
            X_q.append(it[j]['utterance'].lower()); X_c.append(cuevec(it[j]['utterance'])); y.append(int(a['列'] == b['列']))
    vec = CountVectorizer(ngram_range=(1, 2), min_df=3)
    Xtr = hstack([vec.fit_transform(X_q), csr_matrix(np.array(X_c))]).tocsr()
    clf = LogisticRegression(max_iter=2000, C=0.5).fit(Xtr, y)
    print(f'问句→"gold 是否保留列"预测器:训练 {len(y)} 个追问轮(非镜像),gold 保留率 {100*np.mean(y):.1f}%')
    # 镜像:部署式答案
    keys, META, SQL, _ = A.load('train'); _, OK, SIG, FORM = load('train')
    Q = {k: D[mids[int(k[0])]]['interaction'][k[1]]['utterance'] for k in keys}
    FIN = {}
    for k in keys:
        g = defaultdict(list)
        for n in A.NM:
            if SIG[(n, k)] is not None: g[SIG[(n, k)]].append(n)
        if not g: FIN[k] = SQL[(A.NM[0], k)]; continue
        best = max(g, key=lambda s: (len(g[s]), -min(A.NM.index(n) for n in g[s])))
        r = max(g[best], key=lambda n: (FORM[(n, k)], -A.NM.index(n)))
        FIN[k] = h1b(SQL[(r, k)], Q[k], True) or SQL[(r, k)]
    jobs = sorted({(s, META[k]['db']) for k in keys for s in (FIN[k], META[k]['gold'])})
    with ProcessPoolExecutor(max_workers=20) as ex: RAW = dict(ex.map(run, jobs, chunksize=64))
    def ok(s, k):
        g = RAW[(META[k]['gold'], META[k]['db'])]; r = RAW.get((s, META[k]['db']))
        if r is None or g is None or canon(r) != canon(g): return False
        return canon(r, True) == canon(g, True) if 'order by' in META[k]['gold'].lower() else True
    OKF = {k: ok(FIN[k], k) for k in keys}
    rows = []
    for k in keys:
        if k[1] == 0: continue
        p = (k[0], k[1] - 1)
        gs, gp, ps, pp = shape(META[k]['gold']), shape(META[p]['gold']), shape(FIN[k]), shape(FIN[p])
        if None in (gs, gp, ps, pp): continue
        rows.append(dict(k=k, ok=OKF[k], prev_ok=OKF[p], q=Q[k], pq=Q[p], g=META[k]['gold'], gprev=META[p]['gold'], f=FIN[k], fprev=FIN[p],
                         gkeep={d: gs[d] == gp[d] for d in gs}, pkeep={d: ps[d] == pp[d] for d in ps},
                         prev_proj_same=gp['列'] == pp['列']))
    bad = [r for r in rows if not r['ok'] and any(r['gkeep'][d] != r['pkeep'][d] for d in r['gkeep'])]
    print(f'\n## A 继承决定错的错轮 {len(bad)} / 追问错轮 {sum(not r["ok"] for r in rows)}')
    c = Counter()
    for r in bad:
        for d in ('列', '分组', '排序条数', '形式'):
            if r['gkeep'][d] != r['pkeep'][d]: c[(d, '该变没变' if r['pkeep'][d] else '该留没留')] += 1
        c[('上一轮', '已错(级联)' if not r['prev_ok'] else '正确')] += 1
        c[('上一轮投影', '与 gold 上一轮相同' if r['prev_proj_same'] else '与 gold 上一轮不同')] += 1
    for kk, v in sorted(c.items()): print(f'  {kk[0]:<8} {kk[1]:<16} {v}')
    # B 问句预测器 vs 模型(列维度)
    Xm = hstack([vec.transform([r['q'].lower() for r in rows]), csr_matrix(np.array([cuevec(r['q']) for r in rows]))]).tocsr()
    pr = clf.predict_proba(Xm)[:, 1]
    gk = np.array([r['gkeep']['列'] for r in rows]); mk = np.array([r['pkeep']['列'] for r in rows]); pk = pr >= 0.5
    print(f'\n## B 列继承决定准确率(镜像追问 {len(rows)} 轮):模型 {100*np.mean(mk == gk):.1f}% / 问句预测器 {100*np.mean(pk == gk):.1f}% / 常数(全不保留) {100*np.mean(~gk):.1f}%')
    wrong = mk != gk
    for th in (0.5, 0.7, 0.8, 0.9):
        conf = (pr >= th) | (pr <= 1 - th)
        fix = np.sum(wrong & conf & (pk == gk)); brk = np.sum(~wrong & conf & (pk != gk))
        print(f'  预测器置信度 ≥{th}:与模型相反且会改对 {fix} / 会改坏 {brk}')
    # 级联口径:只看上一轮部署正确的轮
    sel = np.array([r['prev_ok'] for r in rows])
    print(f'  上一轮部署正确的 {sel.sum()} 轮:模型 {100*np.mean((mk == gk)[sel]):.1f}% / 预测器 {100*np.mean((pk == gk)[sel]):.1f}%')
    # C 导出
    with open('src/experiments/e176_carry_errors/dissect_cases.txt', 'w', encoding='utf-8') as f:
        for n, r in enumerate([r for r in bad if r['gkeep']['列'] != r['pkeep']['列']]):
            f.write(f'##### [{n}] {r["k"]} 方向={"该变没变" if r["pkeep"]["列"] else "该留没留"} 上一轮部署{"对" if r["prev_ok"] else "错"}\n'
                    f'  上一问: {r["pq"]}\n  本问:   {r["q"]}\n  gold 上一轮: {r["gprev"]}\n  gold 本轮:   {r["g"]}\n'
                    f'  部署上一轮: {r["fprev"]}\n  部署本轮:   {r["f"]}\n\n')
    print('列维度错轮原文 → dissect_cases.txt')


if __name__ == '__main__':
    main()
