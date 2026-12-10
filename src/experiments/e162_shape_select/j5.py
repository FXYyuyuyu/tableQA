#!/usr/bin/env python3
"""e162 J5:答案形状一致性打分作选择证据(train 镜像设计,零 GPU;gold 只用于训练标签与打分)。

形状标签(8 类)= 投影 {*, 1 列, 2 列, 3+ 列} × {结果恰 1 行, 多行/空}。
  gold 标签:gold SQL 顶层投影 + gold 原库执行行数;簇标签:簇代表 SQL 顶层投影 + 其原库执行行数。
期望形状分类器:TF-IDF(当前问句 1–3 元 + 上一问句)+ 轮次 → 8 类多项逻辑回归;全部 train 轮训练,按库分组 5 折折外预测给镜像轮打分。
选择规则:数票胜出簇 W;若另一簇 C 的 log P(形状_C|问句) − log P(形状_W|问句) > δ(且 C 票数 ≥ m)→ 改选 C(多个取分最高者)。
报:① 多数票错但池内有正解的轮中,正确簇与 W 形状不同的比例(证据可覆盖面);② 分类器在这些轮上把正确簇排在 W 前面的比例;
   ③ δ × m 网格上的开火 / 改对 / 改错 / 净。盈亏线:改选精度 > 50%。
"""
import json, os, re, sys
import numpy as np
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = ['src/experiments/e149_oracle_anatomy']
import anatomy as A
from transform_probe import canon, run
import sqlglot
from sqlglot import exp
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from mtsql.data.loader import load_dialogues

LABS = [f'{p}|{r}' for p in ('*', '1', '2', '3+') for r in ('一行', '多行')]


def proj_kind(sql):
    try: t = sqlglot.parse_one(sql, read='sqlite')
    except Exception: return None
    s = t if isinstance(t, exp.Select) else (t.find(exp.Select) if t is not None else None)
    if s is None: return None
    if any(isinstance(e, exp.Star) or (isinstance(e, exp.Column) and isinstance(e.this, exp.Star)) for e in s.expressions): return '*'
    n = len(s.expressions)
    return '1' if n == 1 else ('2' if n == 2 else '3+')


def label(sql, rows):
    p = proj_kind(sql)
    if p is None or rows is None: return None
    return f'{p}|{"一行" if len(rows) == 1 else "多行"}'


def main():
    D = load_dialogues('sparc', 'train')
    X = []
    for di, d in enumerate(D):
        prev = ''
        for j, t in enumerate(d['interaction']):
            X.append(dict(di=di, j=j, db=d['database_id'], q=t['utterance'], prev=prev, gold=t['query'])); prev = t['utterance']
    with ProcessPoolExecutor(max_workers=20) as ex:
        GR = dict(ex.map(run, sorted({(x['gold'], x['db']) for x in X}), chunksize=64))
    y = [label(x['gold'], GR[(x['gold'], x['db'])]) for x in X]
    idx = [i for i, v in enumerate(y) if v is not None]
    print(f'train {len(X)} 轮,可标形状 {len(idx)};形状分布:' + ' / '.join(f'{k} {100*v/len(idx):.0f}%' for k, v in Counter(y[i] for i in idx).most_common()))

    def feats(vec, rows, fit=False):
        cur = [r['q'].lower() for r in rows]; pr = [r['prev'].lower() for r in rows]
        a = vec[0].fit_transform(cur) if fit else vec[0].transform(cur)
        b = vec[1].fit_transform(pr) if fit else vec[1].transform(pr)
        num = csr_matrix(np.array([[r['j'] == 0, r['j'] == 1, r['j'] >= 2] for r in rows], float))
        return hstack([a, b * 0.5, num]).tocsr()
    groups = np.array([X[i]['db'] for i in idx]); yy = np.array([LABS.index(y[i]) for i in idx])
    PROB = np.zeros((len(X), len(LABS)))
    for tr, te in GroupKFold(n_splits=5).split(idx, yy, groups):
        vec = (TfidfVectorizer(ngram_range=(1, 3), min_df=2, sublinear_tf=True), TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True))
        clf = LogisticRegression(max_iter=3000, C=2.0)
        clf.fit(feats(vec, [X[idx[i]] for i in tr], fit=True), yy[tr])
        P = clf.predict_proba(feats(vec, [X[idx[i]] for i in te]))
        full = np.full((len(te), len(LABS)), 1e-6); full[:, clf.classes_] = P
        for a, i in enumerate(te): PROB[idx[i]] = full[a]
    acc = np.mean([PROB[idx[i]].argmax() == yy[i] for i in range(len(idx))])
    print(f'期望形状分类器(按库 5 折折外)8 类准确率 {100*acc:.1f}%(多数类基率 {100*Counter(yy).most_common(1)[0][1]/len(yy):.1f}%)')

    mids = json.load(open('src/experiments/e147_train_mirror/mirror_ids.json'))
    pos = {di: i for i, di in enumerate(mids)}
    byk = {(str(pos[x['di']]), x['j']): i for i, x in enumerate(X) if x['di'] in pos}
    keys, META, SQL, _ = A.load('train')
    assert all(X[byk[k]]['gold'].strip() == META[k]['gold'].strip() for k in keys)
    jobs = sorted({(SQL[(n, k)], META[k]['db']) for n in A.NM for k in keys} | {(META[k]['gold'], META[k]['db']) for k in keys})
    with ProcessPoolExecutor(max_workers=20) as ex: RAW = dict(ex.map(run, jobs, chunksize=64))
    CAN = {a: canon(r) for a, r in RAW.items()}

    def ok(s, k):
        g = (META[k]['gold'], META[k]['db']); c = CAN.get((s, META[k]['db']))
        if c is None or c != CAN[g]: return False
        return canon(RAW[(s, META[k]['db'])], True) == canon(RAW[g], True) if 'order by' in META[k]['gold'].lower() else True
    N = len(keys); T = []
    for k in keys:
        g = defaultdict(list)
        for n in A.NM:
            c = CAN.get((SQL[(n, k)], META[k]['db']))
            if c is not None: g[c].append(n)
        if not g: continue
        order = sorted(g, key=lambda c: (-len(g[c]), min(A.NM.index(n) for n in g[c])))
        cl = []
        for c in order:
            r = max(g[c], key=lambda n: (float(A.E.SIGN @ A.E.form(SQL[(n, k)])), -A.NM.index(n)))
            lab = label(SQL[(r, k)], RAW[(SQL[(r, k)], META[k]['db'])])
            sc = np.log(PROB[byk[k]][LABS.index(lab)]) if lab else None
            cl.append(dict(votes=len(g[c]), ok=ok(SQL[(r, k)], k), lab=lab, sc=sc))
        T.append((k, cl))
    M = [(k, cl) for k, cl in T if not cl[0]['ok'] and any(c['ok'] for c in cl[1:])]
    diff = [(k, cl) for k, cl in M if next(c for c in cl[1:] if c['ok'])['lab'] != cl[0]['lab']]
    rank = [(k, cl) for k, cl in diff if cl[0]['sc'] is not None and next(c for c in cl[1:] if c['ok'])['sc'] is not None
            and next(c for c in cl[1:] if c['ok'])['sc'] > cl[0]['sc']]
    base = sum(cl[0]['ok'] for k, cl in T)
    print(f'\n镜像 {N} 轮,数票 {100*base/N:.2f};多数票错但池内有正解 {len(M)} 轮')
    print(f'  ① 其中正确簇与胜出簇形状不同 {len(diff)}({100*len(diff)/max(len(M),1):.0f}%)= 证据可覆盖面')
    print(f'  ② 形状不同的轮里,分类器把正确簇排在胜出簇前 {len(rank)}/{len(diff)}({100*len(rank)/max(len(diff),1):.0f}%)')
    ok_right = [(k, cl) for k, cl in T if cl[0]['ok'] and len(cl) > 1 and any(c['lab'] != cl[0]['lab'] for c in cl[1:])]
    worse = sum(1 for k, cl in ok_right if cl[0]['sc'] is not None and any(c['sc'] is not None and c['lab'] != cl[0]['lab'] and c['sc'] > cl[0]['sc'] for c in cl[1:]))
    print(f'  反面:数票已对且存在形状不同簇的 {len(ok_right)} 轮里,有某个错簇形状分更高 {worse}({100*worse/max(len(ok_right),1):.0f}%)')
    print(f'\n  {"δ":>5}{"m":>3}{"开火":>6}{"改对":>6}{"改错":>6}{"净":>6}{"精度":>7}')
    for m in (1, 2, 3):
        for d in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0):
            fire = win = loss = 0
            for k, cl in T:
                w = cl[0]
                if w['sc'] is None: continue
                alt = [c for c in cl[1:] if c['sc'] is not None and c['votes'] >= m and c['lab'] != w['lab'] and c['sc'] - w['sc'] > d]
                if not alt: continue
                c = max(alt, key=lambda c: c['sc']); fire += 1
                win += c['ok'] and not w['ok']; loss += w['ok'] and not c['ok']
            print(f'  {d:>5.1f}{m:>3}{fire:>6}{win:>6}{loss:>6}{win-loss:>+6}{100*win/max(win+loss,1):>6.0f}%')


if __name__ == '__main__':
    main()
