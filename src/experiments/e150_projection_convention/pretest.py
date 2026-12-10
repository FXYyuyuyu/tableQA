#!/usr/bin/env python3
"""e150 预测试(零 GPU):SParC 训练集的投影标注习惯——gold 何时写 SELECT *——能否只从问句预测;
能的话,只在预测为 SELECT * 的轮上给池顶答案造 SELECT * 变体,看救回与新答案精度是否远好于盲改(e149 T2:精度 1.3%)。

A. 可预测性:全部 train 轮,标签 = gold 顶层投影为 *;特征只用推理时可见的量(当前问句 1–3 元词组、轮次、长度);
   逻辑回归,按数据库分组 5 折;报 AUC、各阈值精度/召回、最强词组。
B. 镜像池应用:用镜像集以外数据库的对话训练,打分镜像集 1233 轮;触发轮上对池内票数最多答案的 SQL 做 SELECT * 变换(e149 T2),
   量救回全错轮、新答案精度、触发率。判对 = 官方口径(列置换不变、双空相等、gold 有 ORDER BY 比行序)。gold 只用于标签与打分。
"""
import json, os, re, sys
import numpy as np
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'e149_oracle_anatomy'))
import anatomy as A
from transform_probe import t2_star, canon, run
import sqlglot
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
from scipy.sparse import hstack, csr_matrix
from mtsql.data.loader import load_dialogues

STAR = re.compile(r'\s*select\s+\*\s+from', re.I)


def rows_of(dialogs):
    X = []
    for di, d in enumerate(dialogs):
        prev_q = ''
        for j, t in enumerate(d['interaction']):
            X.append(dict(di=di, j=j, db=d['database_id'], q=t['utterance'], prev_q=prev_q, gold=t['query'],
                          y=int(bool(STAR.match(t['query'])))))
            prev_q = t['utterance']
    return X


def featurize(vec, X, fit=False):
    txt = [x['q'].lower() for x in X]
    T = vec.fit_transform(txt) if fit else vec.transform(txt)
    num = csr_matrix(np.array([[x['j'] == 0, x['j'] == 1, x['j'] >= 2, min(len(x['q'].split()), 30) / 30] for x in X], float))
    return hstack([T, num]).tocsr()


def new_model():
    return (TfidfVectorizer(ngram_range=(1, 3), min_df=3, sublinear_tf=True),
            LogisticRegression(C=2.0, max_iter=2000, class_weight='balanced'))


def main():
    D = load_dialogues('sparc', 'train'); X = rows_of(D)
    y = np.array([x['y'] for x in X]); groups = np.array([x['db'] for x in X])
    print(f'A. train 共 {len(X)} 轮,gold 为 SELECT * 的 {y.sum()}({100*y.mean():.1f}%);按轮次:'
          + ' / '.join(f'轮{j} {100*np.mean([x["y"] for x in X if min(x["j"],3)==j]):.1f}%' for j in range(4)))
    oof = np.zeros(len(X))
    for tr, te in GroupKFold(n_splits=5).split(X, y, groups):
        vec, clf = new_model()
        clf.fit(featurize(vec, [X[i] for i in tr], fit=True), y[tr])
        oof[te] = clf.predict_proba(featurize(vec, [X[i] for i in te]))[:, 1]
    print(f'  按库分组 5 折 AUC {roc_auc_score(y, oof):.3f}')
    print(f'  {"阈值":>6}{"触发率":>8}{"精度":>8}{"召回":>8}')
    for th in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
        f = oof >= th
        print(f'  {th:>6.2f}{100*f.mean():>7.1f}%{100*y[f].mean() if f.any() else 0:>7.1f}%{100*(f & (y==1)).sum()/y.sum():>7.1f}%')
    vec, clf = new_model(); clf.fit(featurize(vec, X, fit=True), y)
    names = list(vec.get_feature_names_out()) + ['首轮', '轮1', '轮2+', '长度']
    w = clf.coef_[0]; order = np.argsort(w)
    print('  最指向 SELECT * 的词组:' + ' / '.join(f'"{names[i]}"' for i in order[::-1][:20]))
    print('  最指向"非 *"的词组:' + ' / '.join(f'"{names[i]}"' for i in order[:12]))

    # ---------------- B. 镜像池应用
    mirror = set(json.load(open(os.path.join(os.path.dirname(HERE), 'e147_train_mirror', 'mirror_ids.json'))))
    mdbs = {D[i]['database_id'] for i in mirror}
    trX = [x for x in X if x['db'] not in mdbs]
    vec, clf = new_model(); clf.fit(featurize(vec, trX, fit=True), np.array([x['y'] for x in trX]))
    keys, META, SQL, _ = A.load('train')
    mids = json.load(open(os.path.join(os.path.dirname(HERE), 'e147_train_mirror', 'mirror_ids.json')))
    pos = {di: i for i, di in enumerate(mids)}                  # traces 的 dialog_id = 镜像子集内序号
    byk = {(str(pos[x['di']]), x['j']): x for x in X if x['di'] in pos}
    bad = [k for k in keys if k not in byk or byk[k]['db'] != META[k]['db'] or byk[k]['gold'].strip() != META[k]['gold'].strip()]
    assert not bad, f'镜像轮与 train 对话编号未对齐:{bad[:3]}'
    Xm = [byk[k] for k in keys]
    # 用 A 的按库分组折外预测:每个镜像轮的分数来自没见过其数据库的模型(排除镜像库后只剩 ~700 轮,会严重欠训练)
    oidx = {id(x): i for i, x in enumerate(X)}
    p = np.array([oof[oidx[id(x)]] for x in Xm])
    print(f'\nB. 镜像池 {len(keys)} 轮(分数 = 按库分组 5 折的折外预测);镜像轮上 AUC {roc_auc_score([x["y"] for x in Xm], p):.3f}')

    # 执行:池内 8 条 + 每轮票数最多答案的 SELECT * 变体 + gold
    def top_sql(k, EXE):
        g = defaultdict(list)
        for n in A.NM:
            c = EXE.get((SQL[(n, k)], META[k]['db']))
            if c is not None: g[c].append(n)
        if not g: return None
        best = max(g, key=lambda c: (len(g[c]), -min(A.NM.index(n) for n in g[c])))
        return SQL[(g[best][0], k)]
    jobs = sorted({(SQL[(n, k)], META[k]['db']) for n in A.NM for k in keys} | {(META[k]['gold'], META[k]['db']) for k in keys})
    with ProcessPoolExecutor(max_workers=20) as ex: RAW = dict(ex.map(run, jobs, chunksize=64))
    CAN = {a: canon(r) for a, r in RAW.items()}
    VAR = {}
    for k in keys:
        s = top_sql(k, CAN)
        try: t = sqlglot.parse_one(s, read='sqlite') if s else None
        except Exception: t = None
        v = t2_star(t) if t is not None else []
        VAR[k] = v[0].sql(dialect='sqlite') if v else None
    vjobs = sorted({(VAR[k], META[k]['db']) for k in keys if VAR[k]} - set(RAW))
    with ProcessPoolExecutor(max_workers=20) as ex: RAW.update(dict(ex.map(run, vjobs, chunksize=64)))
    for a in vjobs: CAN[a] = canon(RAW[a])
    gold = {k: (META[k]['gold'], META[k]['db']) for k in keys}

    def ok(s, k):
        c = CAN.get((s, META[k]['db']))
        if c is None or c != CAN[gold[k]]: return False
        if 'order by' in META[k]['gold'].lower():
            return canon(RAW[(s, META[k]['db'])], True) == canon(RAW[gold[k]], True)
        return True
    pool_ok = {k: any(ok(SQL[(n, k)], k) for n in A.NM) for k in keys}
    pool_ans = {k: {CAN.get((SQL[(n, k)], META[k]['db'])) for n in A.NM} for k in keys}
    N = len(keys); nstar = sum(x['y'] for x in Xm)
    print(f'  镜像池 pass@8 {100*sum(pool_ok.values())/N:.2f};gold 为 SELECT * 的 {nstar} 轮,池已答对 '
          f'{sum(pool_ok[k] for k, x in zip(keys, Xm) if x["y"])}')
    print(f'  {"规则":<22}{"触发率":>7}{"新答案轮":>8}{"新答案精度":>10}{"救回全错":>8}{"oracle+":>8}')
    for name, fire in [('盲改(所有可改轮)', lambda i: True)] + [(f'预测 p≥{th}', (lambda th: lambda i: p[i] >= th)(th)) for th in (0.5, 0.6, 0.7, 0.8, 0.9)]:
        fired = new = new_ok = res = 0
        for i, k in enumerate(keys):
            if not VAR[k] or not fire(i): continue
            fired += 1
            c = CAN.get((VAR[k], META[k]['db']))
            if c is None or c in pool_ans[k]: continue
            new += 1; o = ok(VAR[k], k); new_ok += o
            if o and not pool_ok[k]: res += 1
        print(f'  {name:<22}{100*fired/N:>6.1f}%{new:>8}{100*new_ok/max(new,1):>9.1f}%{res:>8}{100*res/N:>+7.2f}')


if __name__ == '__main__':
    main()
