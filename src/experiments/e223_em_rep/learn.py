#!/usr/bin/env python3
"""e223:簇内代表的 EM 导向选择器(train 镜像集设计,按库 5 折交叉验证)。
候选 = 胜出簇(同执行签名)内各成员;特征 = AST 结构(表数 / 连接数 / 子查询 / IN 子查询 / COUNT(*) / COUNT(列) / DISTINCT / 选择列数 /
表别名 T1 风格 / ORDER / LIMIT / GROUP / HAVING / 集合运算 / SELECT * / 词元数)减去簇内均值,加来源链独热。
成对 logistic(簇内 EM 对 vs EM 错的差分);打分取最高者。报:EM 改对 / 改错(轮级)、对话级 IM-EM 段数变化,首轮 / 追问。"""
import json, os, sys, re
import numpy as np
from collections import defaultdict
from sklearn.linear_model import LogisticRegression
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e202_post_checks']
import sqlglot
from sqlglot import exp

CHAINS = ['e055首轮池', '两步规划', '编辑式', 'O·e170槽', 'e005', 'A7', '链式改写v2', '编辑词表']
FN = ['tables', 'joins', 'subq', 'in_subq', 'cnt_star', 'cnt_col', 'distinct', 'nsel', 'alias_t', 'order', 'limit', 'group', 'having', 'setop', 'star', 'ntok']


def feats(sql):
    s = sql or ''
    try: a = sqlglot.parse_one(s.replace('"', "'"), read='sqlite')
    except Exception: a = None
    if a is None: return np.zeros(len(FN))
    sel = a if isinstance(a, exp.Select) else a.find(exp.Select)
    cs = list(a.find_all(exp.Count))
    f = dict(tables=len(list(a.find_all(exp.Table))), joins=len(list(a.find_all(exp.Join))), subq=len(list(a.find_all(exp.Select))) - 1,
             in_subq=sum(1 for x in a.find_all(exp.In) if x.args.get('query') is not None or x.find(exp.Select) is not None),
             cnt_star=sum(1 for c in cs if isinstance(c.this, exp.Star)), cnt_col=sum(1 for c in cs if not isinstance(c.this, exp.Star)),
             distinct=int(a.find(exp.Distinct) is not None), nsel=len(sel.expressions) if sel is not None else 0,
             alias_t=int(bool(re.search(r'\bAS\s+T\d\b', s, re.I))), order=int(a.find(exp.Order) is not None), limit=int(a.find(exp.Limit) is not None),
             group=int(a.find(exp.Group) is not None), having=int(a.find(exp.Having) is not None),
             setop=int(isinstance(a, (exp.Union, exp.Intersect, exp.Except))), star=int(bool(re.search(r'select\s+\*', s, re.I))), ntok=len(s.split()) / 10)
    return np.array([f[n] for n in FN], float)


def build(rows, SQ):
    X = []
    for r in rows:
        k = tuple(r['key']); F = np.array([feats(SQ[(n, k)]) for n in r['mem']])
        F = F - F.mean(0)
        oh = np.array([[float(n == c) for c in CHAINS] for n in r['mem']])
        X.append(np.hstack([F, oh]))
    return X


def main():
    import j5 as J
    d = J.build('train'); SQ = d['SQ']; META = d['META']
    rows = json.load(open('src/experiments/e223_em_rep/rows_train.json'))
    X = build(rows, SQ)
    dbs = sorted({META[tuple(r['key'])]['db'] for r in rows}); rng = np.random.RandomState(0); rng.shuffle(dbs)
    fold = {db: i % 5 for i, db in enumerate(dbs)}
    choice = {}
    for f in range(5):
        P, Y = [], []
        for r, x in zip(rows, X):
            if fold[META[tuple(r['key'])]['db']] == f: continue
            pos = [i for i, n in enumerate(r['mem']) if r['ems'][n]]; neg = [i for i, n in enumerate(r['mem']) if not r['ems'][n]]
            for i in pos:
                for j in neg: P.append(x[i] - x[j]); Y.append(1); P.append(x[j] - x[i]); Y.append(0)
        m = LogisticRegression(C=1.0, max_iter=2000).fit(np.array(P), np.array(Y))
        for r, x in zip(rows, X):
            if fold[META[tuple(r['key'])]['db']] != f: continue
            sc = x @ m.coef_[0]
            choice[tuple(r['key'])] = r['mem'][int(np.argmax(sc + 1e-9 * -np.arange(len(sc))))]
    for t in ('首轮', '追问', '全部'):
        w = l = n = 0
        for r in rows:
            k = tuple(r['key'])
            if (t == '首轮' and k[1] != 0) or (t == '追问' and k[1] == 0): continue
            n += 1; a, b = r['ems'][r['rep']], r['ems'][choice[k]]
            w += b and not a; l += a and not b
        print(f'{t}: {n} 轮,EM 改对 {w} / 改错 {l}(净 {w - l:+d},{100*(w-l)/n:+.2f}pp)')
    D = defaultdict(lambda: [True, True])
    for r in rows:
        k = tuple(r['key']); D[k[0]][0] &= r['ems'][r['rep']]; D[k[0]][1] &= r['ems'][choice[k]]
    a = sum(v[0] for v in D.values()); b = sum(v[1] for v in D.values())
    print(f'IM-EM(简化数票):{a}/{len(D)} → {b}/{len(D)}({100*(b-a)/len(D):+.2f}pp)')
    m = LogisticRegression(C=1.0, max_iter=2000)
    P, Y = [], []
    for r, x in zip(rows, X):
        pos = [i for i, n in enumerate(r['mem']) if r['ems'][n]]; neg = [i for i, n in enumerate(r['mem']) if not r['ems'][n]]
        for i in pos:
            for j in neg: P.append(x[i] - x[j]); Y.append(1); P.append(x[j] - x[i]); Y.append(0)
    m.fit(np.array(P), np.array(Y))
    print('全量权重:' + ' '.join(f'{n}={w:+.2f}' for n, w in zip(FN + CHAINS, m.coef_[0])))
    json.dump(dict(names=FN + CHAINS, coef=m.coef_[0].tolist()), open('src/experiments/e223_em_rep/model.json', 'w'), ensure_ascii=False)


if __name__ == '__main__':
    main()
