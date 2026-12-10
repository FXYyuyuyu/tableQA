#!/usr/bin/env python3
"""e323 步骤 1c:免 gold 的自足追问检测(P6 独立模式的第二触发条件)。
标签(只用于设计与评估):gold 锚点 ∈ {更早轮, 无依赖}(anchor_labels.label)。
特征只用 当前问句 / 历史问句 / 上一轮 SQL(设计时用 gold 上一轮 SQL 作代理，dev 上另用 P6 自己的上一轮预测复核)。
模型:SParC train + CoSQL train 合并拟合一个逻辑回归(两数据集同一规则、同一阈值),在两个 dev 上评 AUC / 精度 / 召回 / 触发率。"""
import json, os, re, sys
import numpy as np
from collections import defaultdict
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'; os.chdir(REPO)
sys.path[:0] = [REPO, 'src', 'src/experiments/e323_anchor_infer']
from mtsql.common import bootstrap_paths; bootstrap_paths()
from mtsql.data.loader import load_dialogues
from anchor_labels import label
import sqlglot
from sqlglot import exp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

REF = re.compile(r"\b(these|those|them|they|their|theirs|it|its|he|she|his|her|him|that|this|such|same|above|previous|former|latter|"
                 r"one|ones|also|too|instead|again|respectively|each of|among|which of|of (?:these|those|them))\b", re.I)
CONT = re.compile(r"^\s*(?:and|also|what about|how about|now|then|just|only|but|or|plus|sort|order|show only|list only|of these|of those|"
                  r"among|which one|which ones|how many of|what is the (?:average|total|count|number) of (?:them|those|these))\b", re.I)
GREET = re.compile(r"^\s*(?:hi|hello|hey|thanks|thank you|great|ok|okay|good|excellent|perfect|cool|awesome)\b", re.I)
NUM = re.compile(r"\b\d+(?:\.\d+)?\b|\"[^\"]+\"|'[^']+'")
TOK = lambda s: re.findall(r"[a-z0-9]+", s.lower())
SCH = {}


def schema(ds):
    if ds not in SCH:
        SCH[ds] = {}
        for d in json.load(open(f'data/{ds}/tables.json')):
            tabs = [(i, t.lower(), o.lower()) for i, (t, o) in enumerate(zip(d['table_names'], d['table_names_original']))]
            cols = defaultdict(set)
            for (ti, cn), (_, co) in zip(d['column_names'], d['column_names_original']):
                if ti >= 0: cols[d['table_names_original'][ti].lower()].add(cn.lower())
            SCH[ds][d['db_id']] = (tabs, cols)
    return SCH[ds]


def mentioned_tables(q, db, ds):
    tabs, cols = schema(ds)[db]; qs = ' ' + ' '.join(TOK(q)) + ' '
    out = set()
    for _, nat, orig in tabs:
        forms = {nat, orig.replace('_', ' '), nat.rstrip('s'), nat + 's'}
        if any(len(f) > 2 and f' {f} ' in qs for f in forms): out.add(orig)
    return out


def sql_tables(sql):
    try: return {t.name.lower() for t in sqlglot.parse_one(sql, read='sqlite').find_all(exp.Table)}
    except Exception: return set()


def feats(q, hist_q, prev_sql, db, ds, j):
    mt = mentioned_tables(q, db, ds); pt = sql_tables(prev_sql); toks = TOK(q)
    prevq = set(TOK(hist_q[-1])) if hist_q else set()
    return [float(bool(REF.search(q))), float(bool(CONT.match(q))), float(bool(GREET.match(q))),
            float(len(mt)), float(bool(mt - pt)), float(bool(mt) and not (mt & pt)), (len(mt & pt) / max(1, len(pt))),
            float(len(toks)) / 20, float(bool(NUM.search(q))), float('|' in q),
            len(set(toks) & prevq) / max(1, len(set(toks)))]   # 去掉轮次:标签"更早轮"随历史轮数机械上升(伪迹)


NAMES = ['指代词', '承接起句', '寒暄起句', '提到表数', '提到新表', '只提新表', '上轮表被提及率', '长度', '含值/数字', '含澄清拼接', '与上一问词重合']


def build(ds, sp):
    X, y, meta = [], [], []
    for di, d in enumerate(load_dialogues(ds, sp)):
        gs = [t['query'] for t in d['interaction']]; qs = [t['utterance'] for t in d['interaction']]
        for j in range(1, len(gs)):
            X.append(feats(qs[j], qs[:j], gs[j - 1], d['database_id'], ds, j)); y.append(label(gs, j)[0] != '上一轮'); meta.append((str(di), j))
    return np.array(X), np.array(y), meta


if __name__ == '__main__':
    D = {(ds, sp): build(ds, sp) for ds in ('sparc', 'cosql') for sp in ('train', 'dev')}
    Xtr = np.vstack([D[('sparc', 'train')][0], D[('cosql', 'train')][0]]); ytr = np.concatenate([D[('sparc', 'train')][1], D[('cosql', 'train')][1]])
    clf = LogisticRegression(max_iter=2000, class_weight='balanced').fit(Xtr, ytr)
    print('系数:', ' '.join(f'{n} {c:+.2f}' for n, c in zip(NAMES, clf.coef_[0])))
    for (ds, sp), (X, y, _) in D.items():
        p = clf.predict_proba(X)[:, 1]
        print(f'{ds} {sp}: 正例率 {100*y.mean():.1f}% AUC {roc_auc_score(y, p):.3f}', end=' |')
        for thr in (0.5, 0.7, 0.8, 0.9):
            f = p >= thr; print(f' 阈 {thr}: 触发 {100*f.mean():.1f}% 精度 {100*y[f].mean() if f.any() else 0:.0f}% 召回 {100*(f&y).sum()/max(1,y.sum()):.0f}%', end=';')
        print()
    import pickle; pickle.dump(clf, open('src/experiments/e323_anchor_infer/selfcontained_clf.pkl', 'wb'))
