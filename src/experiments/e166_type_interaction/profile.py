#!/usr/bin/env python3
"""(1) 指定顺序的 pass@k(e055 → e057 → 规划 → 编辑 → 链改 → 词表 → e005 → e007);
(2) 候选"相对专长"画像:按 gold SQL 结构(sqlglot AST)/ 追问改动 / 问句特征 切分,
    相对优势 = [候选在 f=1 上 − 池均值] − [候选在 f=0 上 − 池均值](差中差,pp),train 与 dev 各算一次;
    少数派正解富集 = P(f | 该候选对且全池 ≤3 条对) / P(f)。只有两划分同号且都 ≥2pp 才标 ✓。"""
import json, os, re, sys
import numpy as np
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src'); sys.path.insert(0, 'src/experiments/e149_oracle_anatomy')
sys.path.insert(0, 'src/experiments/e166_type_interaction')
import anatomy as A
from interaction import rel
import sqlglot
from sqlglot import exp
Z = np.load('src/experiments/e166_type_interaction/Y_pool8.npz'); NM = list(Z['names']); SH = [A.SHORT[n] for n in NM]
ORDER = ['e055', 'e057', '规划', '编辑', '链改', '词表', 'e005', 'e007']

def meta(split):
    keys, META, _, _ = A.load(split)
    if split == 'train':
        Q = {}
        for l in open(f'src/runs/{A.TRAIN[NM[0]]}/traces.jsonl', encoding='utf-8'):
            t = json.loads(l); Q[(str(t['dialog_id']), int(t['turn_id']))] = t['question']
    else:
        Q = {(str(r['dialog_id']), int(r['turn_id'])): r['question'] for r in map(json.loads, open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8'))}
    return keys, META, Q

def feats(gold, q, tid, prevgold):
    f = {}
    try: t = sqlglot.parse_one(gold, read='sqlite')
    except Exception: t = None
    if t is not None:
        sel = t if isinstance(t, exp.Select) else None
        f['集合运算(UNION/INTERSECT/EXCEPT)'] = isinstance(t, (exp.Union, exp.Intersect, exp.Except))
        f['嵌套子查询'] = any(True for s in t.find_all(exp.Subquery)) or any(isinstance(x.args.get('query'), exp.Select) or isinstance(x.args.get('query'), exp.Subquery) for x in t.find_all(exp.In))
        f['GROUP BY'] = bool(t.find(exp.Group)); f['HAVING'] = bool(t.find(exp.Having))
        nt = len({x.name.lower() for x in t.find_all(exp.Table)})
        f['多表(≥2表)'] = nt >= 2; f['多表(≥3表)'] = nt >= 3
        f['排序+LIMIT(最值)'] = bool(t.find(exp.Order)) and bool(t.find(exp.Limit))
        f['聚合函数'] = bool(t.find(exp.AggFunc))
        w = t.find(exp.Where)
        f['WHERE ≥2 条件'] = bool(w) and bool(w.find(exp.And) or w.find(exp.Or))
        f['否定(NOT/!=/EXCEPT)'] = bool(t.find(exp.Not)) or bool(t.find(exp.NEQ)) or isinstance(t, exp.Except)
        f['SELECT *'] = bool(sel) and any(isinstance(e, exp.Star) for e in sel.expressions)
        f['DISTINCT'] = bool(t.find(exp.Distinct))
    f['追问轮'] = tid > 0
    if tid > 0 and prevgold:
        r = rel(prevgold, gold)
        f['追问:加条件'] = r == '加条件'; f['追问:换投影'] = r == '换投影'; f['追问:换表/新话题'] = r == '换表/新话题'
        f['追问:多处同时改'] = r == '多处同时改'
    f['问句含指代'] = bool(re.search(r'\b(them|those|these|they|their|its|it|that one|this one|which one)\b', ' ' + q.lower() + ' '))
    return f

print('######## (1) 指定顺序 pass@k:' + ' → '.join(ORDER))
PK = {}
for split in ('dev', 'train'):
    Y = Z[split]; idx = [SH.index(s) for s in ORDER]; prev = 0; rows = []
    for k in range(1, 9):
        v = 100 * Y[:, idx[:k]].any(1).mean(); j = idx[k - 1]
        uniq = int((Y[:, j] & (Y[:, [i for i in range(8) if i != j]].sum(1) == 0)).sum())
        rows.append((ORDER[k - 1], 100 * Y[:, j].mean(), v, v - prev, uniq)); prev = v
    PK[split] = rows
print(f'{"k":>2} {"加入":<6}{"dev单链":>8}{"dev pass@k":>11}{"+Δ":>7}{"train单链":>10}{"train pass@k":>13}{"+Δ":>7}{"独有正解dev/train":>18}')
for k in range(8):
    d, t = PK['dev'][k], PK['train'][k]
    print(f'{k+1:>2} {d[0]:<6}{d[1]:>8.2f}{d[2]:>11.2f}{d[3]:>+7.2f}{t[1]:>10.2f}{t[2]:>13.2f}{t[3]:>+7.2f}{f"{d[4]}/{t[4]}":>18}')

print('\n######## (2) 候选相对专长(差中差 pp;dev / train;✓=两划分同号且|值|≥2)')
DID, ENR, NF = {}, {}, {}
for split in ('dev', 'train'):
    keys, META, Q = meta(split); Y = Z[split]; KS = set(keys)
    F = [feats(META[k]['gold'], Q[k], k[1], META[(k[0], k[1]-1)]['gold'] if (k[0], k[1]-1) in KS else None) for k in keys]
    names = sorted({n for f in F for n in f}, key=lambda n: list(F[0]).index(n) if n in F[0] else 99)
    mean = Y.mean(1); minor = Y.sum(1) <= 3
    for n in names:
        has = np.array([f.get(n) is True for f in F]); lab = np.array([n in f for f in F]); no = lab & ~has
        NF[(split, n)] = (int(has.sum()), int(no.sum()))
        if has.sum() < 30 or no.sum() < 30: continue
        for j, s in enumerate(SH):
            DID[(split, n, s)] = 100 * ((Y[has, j].mean() - mean[has].mean()) - (Y[no, j].mean() - mean[no].mean()))
            mr = Y[:, j] & minor & lab
            ENR[(split, n, s)] = (has[mr].mean() / has[lab].mean()) if mr.sum() >= 5 else np.nan
feat_names = [n for n in dict.fromkeys(k[1] for k in DID) if ('dev', n, SH[0]) in DID and ('train', n, SH[0]) in DID]
print(f'{"特征(gold/问句)":<30}{"轮数dev/train":>14}' + ''.join(f'{s:>13}' for s in ORDER))
HITS = []
for n in feat_names:
    cells = []
    for s in ORDER:
        a, b = DID[('dev', n, s)], DID[('train', n, s)]
        ok = np.sign(a) == np.sign(b) and min(abs(a), abs(b)) >= 2
        if ok: HITS.append((n, s, a, b, ENR[('dev', n, s)], ENR[('train', n, s)]))
        cells.append(f'{a:+5.1f}/{b:+5.1f}{"✓" if ok else " "}')
    print(f'{n:<30}' + format(str(NF[('dev', n)][0]) + '/' + str(NF[('train', n)][0]), '>14') + ''.join(f'{c:>13}' for c in cells))
print('\n######## 两划分一致的相对专长(按候选)+ 少数派正解富集(dev/train;>1 = 该候选的少数派正解更集中在此类)')
for s in ORDER:
    hs = [h for h in HITS if h[1] == s]
    print(f'\n{s}:' + ('' if hs else ' 无'))
    for n, _, a, b, ea, eb in sorted(hs, key=lambda h: -(h[2] + h[3])):
        print(f'   {"强" if a > 0 else "弱"}于池均  {n:<30} dev {a:+5.1f} / train {b:+5.1f}   富集 {ea:.2f}/{eb:.2f}')

# ---- 零假设:每个划分内独立打乱轮的特征向量(整行一起打乱,保留特征间相关),看"两划分同号且≥2pp"的格数
FE = {}
for split in ('dev', 'train'):
    keys, META, Q = meta(split); KS = set(keys)
    F = [feats(META[k]['gold'], Q[k], k[1], META[(k[0], k[1]-1)]['gold'] if (k[0], k[1]-1) in KS else None) for k in keys]
    FE[split] = F
def did_all(split, perm):
    Y = Z[split]; F = [FE[split][i] for i in perm]; mean = Y.mean(1); out = {}
    for n in feat_names:
        has = np.array([f.get(n) is True for f in F]); lab = np.array([n in f for f in F]); no = lab & ~has
        # 追问类特征:打乱只在追问轮之间进行,保证标签总体不变
        for j, s in enumerate(SH):
            out[(n, s)] = 100 * ((Y[has, j].mean() - mean[has].mean()) - (Y[no, j].mean() - mean[no].mean()))
    return out
rng = np.random.default_rng(7); cnt = []
def fperm(split):
    F = FE[split]; idx = np.arange(len(F)); fu = np.array([f['追问轮'] for f in F])
    p = idx.copy(); p[~fu] = rng.permutation(idx[~fu]); p[fu] = rng.permutation(idx[fu]); return p
for _ in range(300):
    a, b = did_all('dev', fperm('dev')), did_all('train', fperm('train'))
    cnt.append(sum(1 for k in a if np.sign(a[k]) == np.sign(b[k]) and min(abs(a[k]), abs(b[k])) >= 2))
cnt = np.array(cnt)
print(f'\n######## 零假设(轮内特征整行打乱,追问/首轮分层,300 次):✓ 格数 均值 {cnt.mean():.1f} / 95% 分位 {np.percentile(cnt, 95):.0f} / 最大 {cnt.max()};实测 {len(HITS)}(共 {len(feat_names)*8} 格),p = {(1+(cnt>=len(HITS)).sum())/301:.4f}')
