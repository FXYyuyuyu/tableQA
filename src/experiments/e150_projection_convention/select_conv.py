#!/usr/bin/env python3
"""e150-C:选择端的标注习惯裁决(train 镜像集上设计;gold 只用于训练预测器标签与打分)。

两个习惯:
  STAR:gold 顶层是否 SELECT *            —— 预测器 p_star(问句),全部 train 轮训练;
  KEY :GROUP BY + 聚合时 gold 是否不带分组键 —— 预测器 p_omit(问句),只在 gold 为 GROUP BY + 聚合的 train 轮上训练。
镜像轮的分数一律取按库分组 5 折的折外预测(不含本库)。

选择:先按现役规则数票(最大簇 → 簇内列名多数 → 写法先验)。若第一、第二大簇在某个习惯上恰好相反
(一个是 SELECT * 另一个不是 / 一个带分组键另一个不带),且预测器强烈指向第二大簇(p ≥ τ 或 p ≤ 1−τ),则改选第二大簇。
报:开火轮数、改对、改错、净增益;以及开火轮上"两簇恰有一个对"的比例(可裁决面)。
"""
import json, os, re, sys
import numpy as np
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'e149_oracle_anatomy'))
import anatomy as A
from transform_probe import canon, run
import sqlglot
from sqlglot import exp
from sklearn.model_selection import GroupKFold
from mtsql.data.loader import load_dialogues
from pretest import rows_of, featurize, new_model, STAR
from groupkey import key_status


def oof_scores(X, y, mask):
    """按库分组 5 折折外预测;只在 mask 为真的轮上训练与打分,其余为 nan。"""
    idx = np.where(mask)[0]; p = np.full(len(X), np.nan)
    groups = np.array([X[i]['db'] for i in idx])
    for tr, te in GroupKFold(n_splits=5).split(idx, y[idx], groups):
        vec, clf = new_model()
        clf.fit(featurize(vec, [X[idx[i]] for i in tr], fit=True), y[idx[tr]])
        p[idx[te]] = clf.predict_proba(featurize(vec, [X[idx[i]] for i in te]))[:, 1]
    return p


def is_star(sql):
    try: t = sqlglot.parse_one(sql, read='sqlite')
    except Exception: return None
    s = t if isinstance(t, exp.Select) else (t.find(exp.Select) if t is not None else None)
    return None if s is None else any(isinstance(e, exp.Star) for e in s.expressions)


def main():
    D = load_dialogues('sparc', 'train'); X = rows_of(D)
    y_star = np.array([x['y'] for x in X])
    ks = [key_status(x['gold']) for x in X]
    y_omit = np.array([1 if k == 'omit' else 0 for k in ks]); m_key = np.array([k is not None for k in ks])
    p_star = oof_scores(X, y_star, np.ones(len(X), bool))
    # KEY 预测器:训练只用 gold 为 GROUP BY+聚合的轮;但推理时要对任何轮打分 ⇒ 对全体轮做折外预测(训练集仍限定 m_key)
    p_omit = np.full(len(X), np.nan)
    groups = np.array([x['db'] for x in X])
    for tr, te in GroupKFold(n_splits=5).split(X, y_omit, groups):
        tr = tr[m_key[tr]]
        vec, clf = new_model(); clf.fit(featurize(vec, [X[i] for i in tr], fit=True), y_omit[tr])
        p_omit[te] = clf.predict_proba(featurize(vec, [X[i] for i in te]))[:, 1]
    from sklearn.metrics import roc_auc_score
    print(f'预测器(按库 5 折):STAR AUC {roc_auc_score(y_star, p_star):.3f};KEY(只在 GROUP BY+聚合轮上评)AUC '
          f'{roc_auc_score(y_omit[m_key], p_omit[m_key]):.3f},该子集不带键基率 {100*y_omit[m_key].mean():.1f}%')

    mids = json.load(open(os.path.join(os.path.dirname(HERE), 'e147_train_mirror', 'mirror_ids.json')))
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

    def clusters(k):
        g = defaultdict(list)
        for n in A.NM:
            c = CAN.get((SQL[(n, k)], META[k]['db']))
            if c is not None: g[c].append(n)
        order = sorted(g, key=lambda c: (-len(g[c]), min(A.NM.index(n) for n in g[c])))
        def rep(mem):
            return max(mem, key=lambda n: (float(A.E.SIGN @ A.E.form(SQL[(n, k)])), -A.NM.index(n)))
        return [(len(g[c]), rep(g[c])) for c in order]

    N = len(keys); base = 0; CL = {}
    for k in keys:
        CL[k] = clusters(k)
        base += bool(CL[k]) and ok(SQL[(CL[k][0][1], k)], k)
    print(f'\n镜像 {N} 轮,数票基线 {100*base/N:.2f}')
    for conv, pscore, feat in (('STAR', p_star, lambda s: is_star(s)), ('KEY', p_omit, lambda s: (None if key_status(s) is None else key_status(s) == 'omit'))):
        cand = []
        for k in keys:
            if len(CL[k]) < 2: continue
            (v1, r1), (v2, r2) = CL[k][0], CL[k][1]
            f1, f2 = feat(SQL[(r1, k)]), feat(SQL[(r2, k)])
            if f1 is None or f2 is None or f1 == f2: continue
            cand.append((k, f1, f2, v1, v2, r1, r2))
        dec = [c for c in cand if ok(SQL[(c[5], c[0])], c[0]) != ok(SQL[(c[6], c[0])], c[0])]
        print(f'\n[{conv}] 前两簇在该习惯上相反的轮 {len(cand)}({100*len(cand)/N:.1f}%),其中恰一簇对 {len(dec)};'
              f'这些轮上第二簇对的比例 {100*sum(ok(SQL[(c[6], c[0])], c[0]) for c in dec)/max(len(dec),1):.0f}%')
        print(f'  {"τ":>5}{"开火":>6}{"改对":>6}{"改错":>6}{"净":>6}{"Δpp":>8}')
        for tau in (0.5, 0.6, 0.7, 0.8, 0.9):
            fire = win = loss = 0
            for k, f1, f2, v1, v2, r1, r2 in cand:
                p = pscore[byk[k]]
                if np.isnan(p): continue
                want = p >= tau if f2 else p <= 1 - tau          # 预测器指向第二簇的习惯
                if not want: continue
                fire += 1; a, b = ok(SQL[(r1, k)], k), ok(SQL[(r2, k)], k)
                win += (b and not a); loss += (a and not b)
            print(f'  {tau:>5.1f}{fire:>6}{win:>6}{loss:>6}{win-loss:>+6}{100*(win-loss)/N:>+8.2f}')


if __name__ == '__main__':
    main()
